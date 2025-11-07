import argparse, os, sys
import numpy as np
from utils import load_image, save_image, show_images
from encryptor import block_shuffle, encrypt_image_stepwise
from decryptor import block_unshuffle, decrypt_image_stepwise

# Set a non-interactive backend for matplotlib if not running in a notebook
try:
    if 'matplotlib.backends' not in sys.modules:
        import matplotlib
        matplotlib.use('Agg')
    # Re-import show_images to use the potentially new backend
    from utils import show_images
except ImportError:
    pass # Continue if matplotlib is not available

def main(image_path):
    # --- Setup and Key Derivation ---
    img = load_image(image_path)
    if img is None:
        return

    # Use file size as the key for block shuffling
    try:
        file_size = os.path.getsize(image_path)
        key = file_size % (2**32)
        print(f"🔑 Using block-shuffle key based on file size: {key}")
    except OSError:
        print("⚠️ Could not get file size. Using a default key of 12345.")
        key = 12345
        
    # Parameters for the chaotic maps: (r, s, a, k)
    # For Logistic-Sine Map, Tent Map, and Chebyshev Map
    params = (3.9, 0.8, 1.7, 3.5) 
    
    # --- 1️⃣ Block Shuffle ---
    print("\n1. Performing Block Shuffle...")
    shuffled_img, perm_blocks, meta = block_shuffle(img, block_size=16, key=key)
    
    # --- 2️⃣ Encrypt ---
    print("2️. Encrypting Image (Permutation, XOR, Diffusion)...")
    enc = encrypt_image_stepwise(shuffled_img, params)
    
    # --- 3️⃣ Decrypt ---
    print("3️. Decrypting Image (Reverse Diffusion, Reverse XOR, Reverse Permutation)...")
    dec = decrypt_image_stepwise(
        enc["cipher_final"], params, enc["P"], enc["key_stream"], enc["nonce"], enc["raw_hash"]
    )
    
    # --- 4️⃣ Block Unshuffle ---
    print("4️. Reversing Block Shuffle...")
    recovered = block_unshuffle(dec["unpermuted"], perm_blocks, meta)
    
    # --- Save and Display ---
    output_dir = "images/outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save final results
    cipher_path = os.path.join(output_dir, "cipher.png")
    decrypted_path = os.path.join(output_dir, "decrypted.png")
    save_image(enc["cipher_final"], cipher_path)
    save_image(recovered, decrypted_path)
    print(f"\n Cipher image saved to: {cipher_path}")
    print(f" Decrypted image saved to: {decrypted_path}")

    # Display Encryption Stages
    show_images(
        [img, shuffled_img, enc["permuted"], enc["xor_stage"], enc["cipher_final"]],
        ["Original", "After Block Shuffle", "After Permutation", "After XOR", "Final Cipher"]
    )

    # Display Decryption Stages
    show_images(
        [enc["cipher_final"], dec["diffusion_reversed"], dec["xor_removed"], dec["unpermuted"], recovered],
        ["Cipher Input", "After Diffusion Reversal", "After XOR Removal", "After Permutation Reversal", "Final Decrypted"]
    )

    # Verification
    # Compare original (cropped to processed size) and recovered image
    original_cropped = img[:recovered.shape[0], :recovered.shape[1], :]
    success = (original_cropped == recovered).all()
    print(f"\n⭐ Decryption successful: {success}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chaotic Image Encryption Demo.")
    parser.add_argument("--image", required=True, help="Path to input image (e.g., images/input.png)")
    args = parser.parse_args()
    main(args.image)