import numpy as np, hashlib, os, math
from utils import to_uint8

def logistic_sine_map(x0, r, s, N):
    """Logistic-Sine chaotic map."""
    x = np.empty(N)
    xv = x0
    for i in range(N):
        xv = r * xv * (1 - xv) + s * np.sin(np.pi * xv)
        xv %= 1.0
        x[i] = xv
    return x

def tent_map(x0, a, N):
    """Tent chaotic map."""
    x = np.empty(N)
    xv = x0
    for i in range(N):
        xv = a * xv if xv < 0.5 else a * (1 - xv)
        xv %= 1.0
        x[i] = xv
    return x

def chebyshev_map(x0, k, N):
    """Chebyshev chaotic map (uses $T_k(x) = \cos(k \cdot \arccos(x))$)."""
    x = np.empty(N)
    # Map x0 in [0, 1) to [-1, 1)
    xv = 2 * (x0 % 1.0) - 1 
    k_int = max(1, int(round(k))) # k must be an integer for the standard map
    for i in range(N):
        # Clip to prevent math domain error in arccos
        xv = np.clip(xv, -0.999999, 0.999999) 
        xv = math.cos(k_int * math.acos(xv))
        # Map back to [0, 1)
        x[i] = (xv + 1.0) * 0.5
    return x

def mixed_sequence(N, seeds, params):
    """Generates a pseudo-random sequence by mixing three chaotic maps."""
    r, s, a, k = params
    x0_lsm, x0_tent, x0_cheb, x0_sel = seeds
    
    # Selection sequence from Logistic-Sine Map
    sel = logistic_sine_map(x0_sel, r, s, N)
    
    # Sequences from the three maps
    seq1 = logistic_sine_map(x0_lsm, r, s, N)
    seq2 = tent_map(x0_tent, a, N)
    seq3 = chebyshev_map(x0_cheb, k, N)
    
    out = np.empty(N)
    
    # Select which sequence to use based on 'sel' value
    idx1 = sel < 1/3
    idx2 = (sel >= 1/3) & (sel < 2/3)
    idx3 = ~(idx1 | idx2) # The rest
    
    out[idx1] = seq1[idx1]
    out[idx2] = seq2[idx2]
    out[idx3] = seq3[idx3]
    
    return out

def derive_seeds_from_sha512(img_bytes, nonce=b''):
    """Derives four initial seeds from the image hash and a nonce."""
    # Hash the image bytes and the nonce
    h = hashlib.sha512(img_bytes + nonce).digest()
    seeds = []
    # Extract 4 seeds from the first 32 bytes of the hash
    for i in range(4):
        # Take 8 bytes, convert to integer, and reduce to 10^12 scale
        z = int.from_bytes(h[i*8:(i+1)*8], 'big') % 10**12
        # Normalize to a float in (1e-6, 1.0) for the chaotic maps
        seeds.append(((z / 10**12) % 0.999999) + 1e-6)
    return tuple(seeds), h

def block_shuffle(img, block_size=16, key=None):
    """Shuffles the image blocks based on a key derived from file size."""
    H, W, C = img.shape
    h_blocks, w_blocks = H // block_size, W // block_size
    
    # Crop the image to be divisible by block_size
    img_crop = img[:h_blocks*block_size, :w_blocks*block_size, :]
    
    # Reshape to (h_blocks, w_blocks, block_size, block_size, C) and then to (N_blocks, block_size, block_size, C)
    blocks = img_crop.reshape(h_blocks, block_size, w_blocks, block_size, C)
    blocks = np.swapaxes(blocks, 1, 2).reshape(h_blocks*w_blocks, block_size, block_size, C)
    
    # Generate permutation based on the key
    N_blocks = h_blocks * w_blocks
    rng = np.random.default_rng(int(key) % (2**32))
    perm = rng.permutation(N_blocks)
    
    # Apply permutation
    shuffled = blocks[perm].reshape(h_blocks, w_blocks, block_size, block_size, C)
    
    # Reshape back to image format
    shuffled = np.swapaxes(shuffled, 1, 2).reshape(h_blocks*block_size, w_blocks*block_size, C)
    
    # Return shuffled image, permutation index, and metadata
    return shuffled, perm, (H, W, C, block_size)

def encrypt_image_stepwise(img, params, nonce=None):
    """Performs the core chaotic encryption steps: Permutation, XOR, and Diffusion."""
    H, W, C = img.shape
    N = H * W # Total number of pixels
    
    # 1. Nonce and Seed Generation
    if nonce is None:
        nonce = os.urandom(16) # Generate a random nonce if none is provided
    
    img_bytes = img.tobytes()
    seeds, raw_hash = derive_seeds_from_sha512(img_bytes, nonce)
    
    # 2. Key Stream Generation
    seq = mixed_sequence(N, seeds, params) # Chaotic sequence generation
    
    # Permutation array P is the sorted indices of the sequence
    P = np.argsort(seq) 
    
    # Key stream for XOR and Diffusion
    key_stream = (np.floor(seq * 256) % 256).astype(np.uint8).reshape(H, W, 1)

    # 3. Permutation (Confusion)
    flat = img.reshape(-1, C) # Flatten image to N_pixels x C
    perm = flat[P].reshape(H, W, C) # Apply permutation P
    
    # 4. XOR with Key Stream
    # key_stream is (H, W, 1), broadcasting over channels C
    after_xor = to_uint8(perm ^ key_stream) 
    
    # 5. Diffusion (Cumulative XOR)
    flat_cipher = after_xor.reshape(-1, C).astype(np.uint8)
    # Key for diffusion is same as XOR key, but flattened and repeated for C channels
    flat_key = np.repeat(key_stream.reshape(-1, 1), C, axis=1).astype(np.uint8) 
    
    # Diffuse: C_i = P_i XOR (C_{i-1} XOR K_i) where C_0 = P_0
    # The actual operation implemented is C_i = C'_i XOR (C_{i-1} XOR K_i) 
    # where C'_i is the output of the XOR stage
    for i in range(1, flat_cipher.shape[0]):
        # The key is XORed with the previous cipher block
        flat_cipher[i] ^= (flat_cipher[i-1] ^ flat_key[i])
        
    cipher_final = flat_cipher.reshape(H, W, C)

    return {
        "permuted": perm,
        "xor_stage": after_xor,
        "cipher_final": cipher_final,
        "P": P,
        "key_stream": key_stream,
        "nonce": nonce,
        "raw_hash": raw_hash
    }