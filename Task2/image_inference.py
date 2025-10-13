import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import argparse


# Same transform as in training
class ConvertRGB:
    def __call__(self, img):
        return img.convert("RGB") if img.mode != "RGB" else img

transform_norm = transforms.Compose([
    ConvertRGB(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5178, 0.5005, 0.4127], [0.2659, 0.2610, 0.2785])
])


def load_model(model_path, device):
    # Get the same model architecture as in training
    model = models.resnet50(weights=None)  
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(),
        nn.Linear(256, 10)
    )

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model


def predict(model, image_path, device):
    # Preprocess the image
    img = Image.open(image_path)
    img_t = transform_norm(img).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        outputs = model(img_t)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        _, top_class = torch.max(probs, dim=1)

    # Predict the class name
    classes = ['dog', 'horse', 'elephant', 'butterfly', 'chicken', 
               'cat', 'cow', 'sheep', 'spider', 'squirrel']
    predicted_label = classes[top_class.item()]
    return predicted_label


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model loading
    model = load_model(args.model_path, device)
    # Prediction
    label = predict(model, args.image_path, device)
    print(label)


if __name__ == "__main__":
    # Argument parsing
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--image_path', type=str, required=True)
    args = parser.parse_args()
    main(args)