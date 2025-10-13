import sys
import os
import subprocess
import tempfile

def extract_animal_from_text(model_dir, text):
    # Call inference script with ner model
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(text)
        input_file = f.name
    cmd = ['python', 'ner_inference.py', '--model_dir', model_dir, '--text', text]
    result = subprocess.run(cmd, capture_output=True, text=True)
    os.unlink(input_file)
    if result.returncode == 0:
        animal = result.stdout.strip()
        if animal:
            return animal.lower()
    return None


def classify_image(model_path, image_path):
    # Call inference script with cnn model
    cmd = ['python', 'image_inference.py', '--model_path', model_path, '--image_path', image_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        pred_class = result.stdout.strip().lower()
        return pred_class
    return None



def main(text, image_path, ner_model_dir, image_model_path):
    extracted_animal = extract_animal_from_text(ner_model_dir, text)
    if not extracted_animal:
        return False  # No animal extracted in text
    
    pred_class = classify_image(image_model_path, image_path)
    if not pred_class:
        return False # No animal found on image
    
    # Check match
    return extracted_animal == pred_class


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python pipeline.py <text> <image_path> <ner_model_dir> <image_model_path>")
        sys.exit(1)
    text = sys.argv[1]
    image_path = sys.argv[2]
    ner_model_dir = './ner_model'
    image_model_path = './CNN_model.pth'
    result = main(text, image_path, ner_model_dir, image_model_path)
    # Provide a boolean value as the output
    print(result)