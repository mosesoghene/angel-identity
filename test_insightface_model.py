"""
InsightFace Model Setup and Testing Script
Tests model loading, embedding extraction, and similarity calculation
"""

import numpy as np
import cv2
from insightface.app import FaceAnalysis
import time
from pathlib import Path


def setup_insightface_model():
    """
    Download and initialize InsightFace buffalo_l model
    """
    print("=" * 60)
    print("InsightFace Model Setup")
    print("=" * 60)

    try:
        # Initialize FaceAnalysis with buffalo_l model
        print("\n[1/5] Initializing FaceAnalysis...")
        app = FaceAnalysis(
            name='buffalo_l',
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )

        print("[2/5] Preparing model (this will download buffalo_l if not present)...")
        app.prepare(ctx_id=0, det_size=(640, 640))

        print("✓ Model loaded successfully!")
        return app

    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return None


def create_sample_image(filename="sample_face.jpg"):
    """
    Create a simple colored rectangle as a placeholder
    In production, use real face images
    """
    # Create a sample image (you should replace this with actual face images)
    img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    cv2.imwrite(filename, img)
    return filename


def test_embedding_extraction(app, image_path):
    """
    Test embedding extraction from an image
    """
    print("\n" + "=" * 60)
    print("Testing Embedding Extraction")
    print("=" * 60)

    try:
        # Read image
        print(f"\n[1/4] Reading image: {image_path}")
        img = cv2.imread(image_path)

        if img is None:
            print(f"✗ Could not read image: {image_path}")
            return None

        print(f"  Image shape: {img.shape}")

        # Detect faces and extract embeddings
        print("[2/4] Detecting faces...")
        start_time = time.time()
        faces = app.get(img)
        inference_time = (time.time() - start_time) * 1000

        if len(faces) == 0:
            print("✗ No faces detected in the image")
            print("  Please provide an image with a clear, frontal face")
            return None

        print(f"✓ Detected {len(faces)} face(s)")
        print(f"  Inference time: {inference_time:.2f}ms")

        # Get the first face
        face = faces[0]

        print("\n[3/4] Face details:")
        print(f"  Bounding box: {face.bbox}")
        print(f"  Detection score: {face.det_score:.4f}")
        print(f"  Embedding shape: {face.embedding.shape}")
        print(f"  Embedding dimensions: {len(face.embedding)}")

        # Verify embedding is 512-dimensional
        print("\n[4/4] Verifying embedding dimensions...")
        assert len(face.embedding) == 512, f"Expected 512 dimensions, got {len(face.embedding)}"
        print("✓ Embedding is 512-dimensional as expected")

        return face.embedding

    except Exception as e:
        print(f"✗ Error during embedding extraction: {e}")
        return None


def test_cosine_similarity(embedding1, embedding2):
    """
    Test cosine similarity calculation between two embeddings
    """
    print("\n" + "=" * 60)
    print("Testing Cosine Similarity")
    print("=" * 60)

    try:
        # Normalize embeddings
        emb1_norm = embedding1 / np.linalg.norm(embedding1)
        emb2_norm = embedding2 / np.linalg.norm(embedding2)

        # Calculate cosine similarity
        similarity = np.dot(emb1_norm, emb2_norm)

        print(f"\nCosine similarity: {similarity:.4f}")
        print(f"Distance: {1 - similarity:.4f}")

        # Interpret similarity
        if similarity > 0.7:
            print("→ High similarity (likely same person)")
        elif similarity > 0.5:
            print("→ Medium similarity (uncertain)")
        else:
            print("→ Low similarity (likely different person)")

        return similarity

    except Exception as e:
        print(f"✗ Error calculating similarity: {e}")
        return None


def benchmark_inference_speed(app, image_path, num_runs=10):
    """
    Benchmark the inference speed
    """
    print("\n" + "=" * 60)
    print(f"Benchmarking Inference Speed ({num_runs} runs)")
    print("=" * 60)

    try:
        img = cv2.imread(image_path)
        if img is None:
            print(f"✗ Could not read image: {image_path}")
            return

        times = []
        for i in range(num_runs):
            start_time = time.time()
            faces = app.get(img)
            elapsed = (time.time() - start_time) * 1000
            times.append(elapsed)

            if (i + 1) % 5 == 0:
                print(f"  Run {i + 1}/{num_runs}: {elapsed:.2f}ms")

        times = np.array(times)
        print(f"\n📊 Benchmark Results:")
        print(f"  Average: {np.mean(times):.2f}ms")
        print(f"  Median: {np.median(times):.2f}ms")
        print(f"  Min: {np.min(times):.2f}ms")
        print(f"  Max: {np.max(times):.2f}ms")
        print(f"  Std Dev: {np.std(times):.2f}ms")

    except Exception as e:
        print(f"✗ Error during benchmarking: {e}")


def main():
    """
    Main function to run all tests
    """
    print("\n🚀 Starting InsightFace Model Tests\n")

    # Setup model
    app = setup_insightface_model()
    if app is None:
        print("\n❌ Model setup failed. Please check your installation.")
        return

    # Prompt for test images
    print("\n" + "=" * 60)
    print("Test Image Setup")
    print("=" * 60)
    print("\nPlease provide paths to test images with clear frontal faces.")
    print("You can use the same image twice to test similarity with itself.")

    image1_path = input("\nEnter path to first test image (or press Enter to skip): ").strip()

    if not image1_path:
        print("\n⚠️  No image provided. Skipping embedding tests.")
        print("To fully test the model, please run again with actual face images.")
        return

    # Test embedding extraction on first image
    embedding1 = test_embedding_extraction(app, image1_path)

    if embedding1 is None:
        return

    # Ask for second image
    image2_path = input("\nEnter path to second test image (or press Enter to use same image): ").strip()

    if not image2_path:
        image2_path = image1_path
        print(f"Using same image: {image1_path}")

    # Test embedding extraction on second image
    embedding2 = test_embedding_extraction(app, image2_path)

    if embedding2 is None:
        return

    # Test similarity
    test_cosine_similarity(embedding1, embedding2)

    # Benchmark
    print("\nWould you like to benchmark inference speed? (y/n): ", end="")
    if input().strip().lower() == 'y':
        benchmark_inference_speed(app, image1_path)

    print("\n" + "=" * 60)
    print("✓ All tests completed successfully!")
    print("=" * 60)
    print("\n📝 Next Steps:")
    print("  1. Test with multiple face images")
    print("  2. Test with different lighting conditions")
    print("  3. Test with different angles and poses")
    print("  4. Proceed to Docker environment setup (Task 1.3)")
    print()


if __name__ == "__main__":
    main()