import numpy as np
from utils import to_uint8

def block_unshuffle(shuffled, perm, meta):
    """Reverses the block shuffling operation."""
    H, W, C, block_size = meta
    h_blocks, w_blocks = H // block_size, W // block_size
    
    # Crop the image to the size that was processed
    shuffled = shuffled[:h_blocks*block_size, :w_blocks*block_size, :]
    
    # Reshape from image to (N_blocks, block_size, block_size, C)
    blocks = shuffled.reshape(h_blocks, block_size, w_blocks, block_size, C)
    blocks = np.swapaxes(blocks, 1, 2).reshape(h_blocks*w_blocks, block_size, block_size, C)
    
    # Calculate the inverse permutation
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(len(perm))
    
    # Apply inverse permutation
    unshuffled = blocks[inv_perm].reshape(h_blocks, w_blocks, block_size, block_size, C)
    
    # Reshape back to image format
    unshuffled = np.swapaxes(unshuffled, 1, 2).reshape(h_blocks*block_size, w_blocks*block_size, C)
    
    return unshuffled

def decrypt_image_stepwise(cipher, params, P, key_stream, nonce, raw_hash):
    """Performs the core chaotic decryption steps: Reverse Diffusion, Reverse XOR, Reverse Permutation."""
    H, W, C = cipher.shape
    # Flatten cipher image and key stream for sequential processing
    flat_cipher = cipher.reshape(-1, C).astype(np.uint8)
    flat_key = np.repeat(key_stream.reshape(-1, 1), C, axis=1).astype(np.uint8)

    # Step 1: Reverse diffusion (Inverse Cumulative XOR)
    diff_reversed = flat_cipher.copy()
    # P'_i = C_i XOR (C_{i-1} XOR K_i) 
    # Reverse loop from N-1 down to 1
    for i in range(flat_cipher.shape[0]-1, 0, -1):
        # We need to compute C'_i = C_i XOR (C_{i-1} XOR K_i)
        # The key is XORed with the previous cipher block
        diff_reversed[i] ^= (diff_reversed[i-1] ^ flat_key[i])
        
    diff_img = diff_reversed.reshape(H, W, C)

    # Step 2: Undo XOR (Inverse XOR)
    # C'_i = P_i XOR K_i, so P_i = C'_i XOR K_i (XOR is its own inverse)
    # key_stream is (H, W, 1), broadcasting over channels C
    after_xor_removed = to_uint8(diff_img ^ key_stream)

    # Step 3: Undo permutation (Inverse Permutation)
    # Calculate inverse permutation invP
    invP = np.empty_like(P)
    invP[P] = np.arange(P.size)
    
    # Apply inverse permutation
    flat = after_xor_removed.reshape(-1, C)
    unpermuted = flat[invP].reshape(H, W, C)

    return {
        "diffusion_reversed": diff_img,
        "xor_removed": after_xor_removed,
        "unpermuted": unpermuted
    }