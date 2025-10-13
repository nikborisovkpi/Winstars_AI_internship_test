# Task 1. Image classification + OOP


### Original task description:
In this task, you need to use a publicly available simple MNIST dataset and build 3 classification
models around it. It should be the following models:
    1) Random Forest;
    2) Feed-Forward Neural Network;
    3) Convolutional Neural Network;
Each model should be a separate class that implements MnistClassifierInterface with 2
abstract methods - train and predict. Finally, each of your three models should be hidden under
another MnistClassifier class. MnistClassifer takes an algorithm as an input parameter.
Possible values for the algorithm are: cnn, rf, and nn for the three models described above.
The solution should contain:
- Interface for models called MnistClassifierInterface.
- 3 classes (1 for each model) that implement MnistClassifierInterface.
- MnistClassifier, which takes as an input parameter the name of the algorithm and
provides predictions with exactly the same structure (inputs and outputs) not depending
on the selected algorithm.
    
### Completing the task
- MnistClassifier.py: I created an interface for models (MnistClassifierInterface), one class for each model that implement MnistClassifierInterface (RandomForestMnist, FeedForwardNN, ConvolutionalNN), and a MnistClassifier class that calls one of three classes for training on the Mnist dataset and image classification. To call a specific model, MnistClassifier accepts the arguments 'rf', 'nn', or 'cnn'.
- Inference.ipynb: Created train and test MNIST datasets, called all three models (RandomForestMnist, FeedForwardNN, ConvolutionalNN) via MnistClassifier(algorithm), and trained them. Showed an example of data classification, visualizing results using the Confusion Matrix and a Classification Report for each trained model.