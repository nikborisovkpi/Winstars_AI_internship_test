# Winstars_AI_internship_test
The goal of this test is to evaluate my skills and knowledge in Data Science and related fields. I need to solve two tasks that contain the exercises related to Machine Learning, Computer Vision, NLP, and regular coding.


### Task 1. Image classification + OOP
In this task, I used a publicly available simple MNIST dataset and build 3 classification
models around it. The following models were created:
1) Random Forest;
2) Feed-Forward Neural Network;
3) Convolutional Neural Network;

Each model should be a separate class that implements MnistClassifierInterface with 2
abstract methods - train and predict. Finally, each of your three models should be hidden under
another MnistClassifier class. MnistClassifer takes an algorithm as an input parameter.
Possible values for the algorithm are: cnn, rf, and nn for the three models described above.



### Task 2. Named entity recognition + image classification
In this task I build an ML pipeline that consists of 2 models responsible for
totally different tasks. The main goal is to understand what the user is asking (NLP) and check if
he is correct or not (Computer Vision). While completing the assignment, I had to:
1) find or collect an animal classification/detection dataset that contains at least 10
classes of animals.
2) train NER model for extracting animal titles from the text. Please use some
transformer-based model (not LLM).
3) Train the animal classification model on your dataset.
4) Build a pipeline that takes as inputs the text message and the image.


#### Before starting install all neccessary libs:
```
pip install -r requirements.txt
```