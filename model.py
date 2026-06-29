import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PurePyTorchMambaBlock(nn.Module):
    """
    A self-contained, pure PyTorch implementation of the Mamba (Selective State Space) block.
    This runs on CPU/GPU without needing compiled custom CUDA kernels.
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        
        # Input projections
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=False)
        
        # 1D Convolution over sequence dimension
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            bias=True,
            padding=d_conv - 1,
            groups=self.d_inner
        )
        
        # Projections to SSM parameters (B, C, dt)
        self.x_proj = nn.Linear(self.d_inner, self.d_state * 2 + self.d_inner, bias=False)
        
        # Projection for step size dt
        self.dt_proj = nn.Linear(self.d_inner, self.d_inner, bias=True)
        
        # Initialize dt bias
        dt_init_std = 0.02
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        # Initialize dt_proj bias to exp(uniform(-7, -2))
        dt_bias = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        self.dt_proj.bias = nn.Parameter(dt_bias)
        
        # S4 parameter A (learnable parameter)
        A_init = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A_init))
        
        # S4 parameter D (feedforward connection)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        
        # Out projection
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)
        
    def forward(self, x):
        """
        x: shape (B, L, D)
        """
        B, L, D = x.shape
        
        # 1. Project input
        projected = self.in_proj(x) # (B, L, 2 * d_inner)
        x_ssm, x_gate = projected.chunk(2, dim=-1) # Each (B, L, d_inner)
        
        # 2. Conv1D along sequence dimension
        # Conv1d expects (B, d_inner, L)
        x_ssm = x_ssm.transpose(1, 2)
        x_ssm = self.conv1d(x_ssm)[:, :, :L] # Crop padding
        x_ssm = x_ssm.transpose(1, 2) # (B, L, d_inner)
        
        x_ssm = F.silu(x_ssm)
        
        # 3. Project to obtain SSM parameters (B, C, dt)
        x_ssm_proj = self.x_proj(x_ssm) # (B, L, d_state * 2 + d_inner)
        dt, B_ssm, C_ssm = torch.split(x_ssm_proj, [self.d_inner, self.d_state, self.d_state], dim=-1)
        
        # Apply step size projection and softplus activation
        dt = F.softplus(self.dt_proj(dt)) # (B, L, d_inner)
        
        # 4. Discretization and Selective Scan Loop
        # A_log shape is (d_inner, d_state), exp(A_log) -> A (d_inner, d_state)
        # We enforce stability by setting -exp(A_log)
        A = -torch.exp(self.A_log) # (d_inner, d_state)
        
        # Sequential scan over sequence length L
        # Hidden state h: shape (B, d_inner, d_state)
        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        y_ssm = torch.zeros(B, L, self.d_inner, device=x.device, dtype=x.dtype)
        
        for t in range(L):
            dt_t = dt[:, t, :].unsqueeze(-1) # (B, d_inner, 1)
            B_t = B_ssm[:, t, :].unsqueeze(1)  # (B, 1, d_state)
            C_t = C_ssm[:, t, :].unsqueeze(-1) # (B, d_state, 1)
            x_t = x_ssm[:, t, :].unsqueeze(-1) # (B, d_inner, 1)
            
            # Discretize: A_bar = exp(dt * A)
            A_bar = torch.exp(dt_t * A.unsqueeze(0)) # (B, d_inner, d_state)
            
            # Discretize: B_bar = dt * B
            B_bar = dt_t * B_t # (B, d_inner, d_state)
            
            # Update state: h_t = A_bar * h_{t-1} + B_bar * x_t
            h = A_bar * h + B_bar * x_t # (B, d_inner, d_state)
            
            # Output: y_t = C_t * h_t + D * x_t
            # y_t is sum over state dimension (dot product with C)
            y_t = torch.matmul(h, C_t).squeeze(-1) # (B, d_inner)
            y_ssm[:, t, :] = y_t + self.D * x_t.squeeze(-1)
            
        # 5. Gating and Out projection
        y_ssm = y_ssm * F.silu(x_gate)
        out = self.out_proj(y_ssm)
        return out


class MultiDirectionalMambaBlock(nn.Module):
    """
    Multi-directional (4-way) scan Mamba wrapper.
    Scans the image feature map in 4 directions:
    1. Horizontal Forward (Left-to-Right)
    2. Horizontal Backward (Right-to-Left)
    3. Vertical Forward (Top-to-Bottom)
    4. Vertical Backward (Bottom-to-Top)
    
    To minimize GPU loop overhead, we stack these 4 scans along the batch dimension
    and process them in parallel with a single Mamba block, then unstack and combine.
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.mamba = PurePyTorchMambaBlock(d_model, d_state, d_conv, expand)
        self.combine = nn.Linear(d_model * 4, d_model)
        
    def forward(self, x, H, W):
        """
        x: (B, L, C) where L = H * W
        H, W: height and width of the feature map
        """
        B, L, C = x.shape
        assert L == H * W, "Sequence length must match H * W"
        
        # Reshape to spatial format for transposing/flipping
        x_spatial = x.view(B, H, W, C)
        
        # 1. Horizontal Forward
        x_h_fwd = x_spatial.reshape(B, L, C)
        
        # 2. Horizontal Backward
        x_h_bwd = torch.flip(x_spatial, dims=[2]).reshape(B, L, C)
        
        # 3. Vertical Forward (Transpose H and W)
        x_v_fwd = x_spatial.transpose(1, 2).reshape(B, L, C)
        
        # 4. Vertical Backward (Transpose H and W, then flip)
        x_v_bwd = torch.flip(x_spatial.transpose(1, 2), dims=[2]).reshape(B, L, C)
        
        # Stack along a new dimension to batch them
        # Shape: (B, 4, L, C)
        stacked = torch.stack([x_h_fwd, x_h_bwd, x_v_fwd, x_v_bwd], dim=1)
        # Reshape to (B * 4, L, C) for single Mamba forward pass
        stacked_flat = stacked.view(B * 4, L, C)
        
        # Run Mamba in parallel for all directions
        out_stacked_flat = self.mamba(stacked_flat)
        
        # Reshape back to (B, 4, L, C)
        out_stacked = out_stacked_flat.view(B, 4, L, C)
        
        # Unstack the directions
        out_h_fwd = out_stacked[:, 0]
        out_h_bwd = out_stacked[:, 1]
        out_v_fwd = out_stacked[:, 2]
        out_v_bwd = out_stacked[:, 3]
        
        # Reverse the flipping and transposing operations
        # 1. Horizontal Forward: no restoration needed
        # 2. Horizontal Backward: flip back along W
        out_h_bwd_spatial = out_h_bwd.view(B, H, W, C)
        out_h_bwd_restored = torch.flip(out_h_bwd_spatial, dims=[2]).reshape(B, L, C)
        
        # 3. Vertical Forward: transpose back (W, H) -> (H, W)
        out_v_fwd_spatial = out_v_fwd.view(B, W, H, C)
        out_v_fwd_restored = out_v_fwd_spatial.transpose(1, 2).reshape(B, L, C)
        
        # 4. Vertical Backward: flip back then transpose back
        out_v_bwd_spatial = out_v_bwd.view(B, W, H, C)
        out_v_bwd_flipped = torch.flip(out_v_bwd_spatial, dims=[2])
        out_v_bwd_restored = out_v_bwd_flipped.transpose(1, 2).reshape(B, L, C)
        
        # Concatenate along the channel dimension
        # Shape: (B, L, C * 4)
        combined_out = torch.cat([out_h_fwd, out_h_bwd_restored, out_v_fwd_restored, out_v_bwd_restored], dim=-1)
        
        # Project back to original channel size
        return self.combine(combined_out)


class ResBlock(nn.Module):
    """
    Lightweight ResNet block with Convolution and InstanceNorm
    """
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(channels, affine=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(channels, affine=True)
        
    def forward(self, x):
        residual = x
        out = F.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return F.relu(out + residual)


class RainMambaUnet(nn.Module):
    """
    Hybrid CNN-Mamba U-Net for Single Image Deraining.
    Features:
    1. Upgraded capacity (supports custom channels and num_blocks per level).
    2. Dynamic input mode (supports detail layer and raw RGB directly).
    3. Multi-directional Mamba bottleneck parallelized for speed.
    4. Residual learning with return_unclamped support.
    """
    def __init__(self, in_channels=3, out_channels=3, base_channels=32, num_blocks=3):
        super().__init__()
        self.base_channels = base_channels
        self.num_blocks = num_blocks
        
        # --- ENCODER ---
        # Level 1: Input to base channels
        self.enc1_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        if num_blocks == 1:
            self.enc1_res = ResBlock(base_channels)
            self.enc2_res = ResBlock(base_channels * 2)
            self.enc3_res = ResBlock(base_channels * 4)
            self.bottleneck_res = ResBlock(base_channels * 4)
            self.dec2_res = ResBlock(base_channels * 2)
            self.dec1_res = ResBlock(base_channels)
        else:
            self.enc1_res = nn.Sequential(*[ResBlock(base_channels) for _ in range(num_blocks)])
            self.enc2_res = nn.Sequential(*[ResBlock(base_channels * 2) for _ in range(num_blocks)])
            self.enc3_res = nn.Sequential(*[ResBlock(base_channels * 4) for _ in range(num_blocks)])
            self.bottleneck_res = nn.Sequential(*[ResBlock(base_channels * 4) for _ in range(num_blocks)])
            self.dec2_res = nn.Sequential(*[ResBlock(base_channels * 2) for _ in range(num_blocks)])
            self.dec1_res = nn.Sequential(*[ResBlock(base_channels) for _ in range(num_blocks)])
        
        # Level 2: Downsample
        self.enc2_down = nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1)
        
        # Level 3: Downsample
        self.enc3_down = nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1)
        
        # --- BOTTLENECK (MAMBA) ---
        d_bottleneck = base_channels * 4
        self.bottleneck_mamba = MultiDirectionalMambaBlock(d_model=d_bottleneck, d_state=8, expand=1.5)
        
        # --- DECODER ---
        # Level 3 to Level 2: Upsample
        self.dec3_up = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        # Skip connection concat yields base_channels * 4 (skip + up)
        self.dec2_conv = nn.Conv2d(base_channels * 4, base_channels * 2, kernel_size=3, padding=1)
        
        # Level 2 to Level 1: Upsample
        self.dec2_up = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        # Skip connection concat yields base_channels * 2
        self.dec1_conv = nn.Conv2d(base_channels * 2, base_channels, kernel_size=3, padding=1)
        
        # Out projection
        self.out_conv = nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1)
        
    def _get_detail_layer(self, x):
        """
        Extracts high-frequency details by subtracting a low-pass blurred version.
        """
        low_pass = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        detail = x - low_pass
        return detail

    def forward(self, x, return_unclamped=False, use_raw_input=True):
        """
        x: (B, 3, H, W)
        """
        # 1. Input preprocessing selection
        if use_raw_input:
            e1 = self.enc1_res(self.enc1_conv(x))
        else:
            x_detail = self._get_detail_layer(x)
            e1 = self.enc1_res(self.enc1_conv(x_detail))
        
        # 2. Encoder
        e2_input = self.enc2_down(e1)
        e2 = self.enc2_res(e2_input)
        
        e3_input = self.enc3_down(e2)
        e3 = self.enc3_res(e3_input)
        
        # 3. Bottleneck (Multi-directional Mamba Sequence Scan)
        B, C, H, W = e3.shape
        e3_flat = e3.permute(0, 2, 3, 1).view(B, H * W, C)
        
        # Apply Mamba sequence processing
        bottleneck_flat = self.bottleneck_mamba(e3_flat, H, W)
        
        # Reshape back to spatial feature map: (B, H*W, C) -> (B, C, H, W)
        bottleneck_map = bottleneck_flat.view(B, H, W, C).permute(0, 3, 1, 2)
        bottleneck_out = self.bottleneck_res(bottleneck_map)
        
        # 4. Decoder with Skip Connections
        d2_up = self.dec3_up(bottleneck_out)
        d2_concat = torch.cat([d2_up, e2], dim=1) # Concat skip connection
        d2 = self.dec2_res(self.dec2_conv(d2_concat))
        
        d1_up = self.dec2_up(d2)
        d1_concat = torch.cat([d1_up, e1], dim=1) # Concat skip connection
        d1 = self.dec1_res(self.dec1_conv(d1_concat))
        
        # 5. Output Rain Streak Layer
        rain_streak_residual = self.out_conv(d1)
        
        # Final clean image reconstruction: Original - Predicted Rain
        unclamped = x - rain_streak_residual
        
        if return_unclamped:
            return unclamped, rain_streak_residual
        return torch.clamp(unclamped, 0.0, 1.0)


if __name__ == '__main__':
    # Test script to verify forward pass
    print("Initializing RainMambaUnet with base_channels=32 and num_blocks=3...")
    model = RainMambaUnet(base_channels=32, num_blocks=3)
    
    # Fake batch of 2 images of size 128x128
    dummy_input = torch.randn(2, 3, 128, 128)
    print(f"Input shape: {dummy_input.shape}")
    
    print("Running forward pass...")
    with torch.no_grad():
        output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    print("Success! Model works perfectly.")

