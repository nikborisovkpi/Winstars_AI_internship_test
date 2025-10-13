# Task 2. Named entity recognition + image classification

### Original task description:
In this task, you will work on building your ML pipeline that consists of 2 models responsible for
totally different tasks. The main goal is to understand what the user is asking (NLP) and check if
he is correct or not (Computer Vision).
You will need to:
    * find or collect an animal classification/detection dataset that contains at least 10
    classes of animals.
    * train NER model for extracting animal titles from the text. Please use some
    transformer-based model (not LLM).
    * Train the animal classification model on your dataset.
    * Build a pipeline that takes as inputs the text message and the image.
 

In general, the flow should be the following:
    1. The user provides a text similar to “There is a cow in the picture.” and an image that
    contains any animal.
    2. Your pipeline should decide if it is true or not and provide a boolean value as the output.
    You should take care that the text input will not be the same as in the example, and the
    user can ask it in a different way.
 

The solution should contain:
    * Jupyter notebook with exploratory data analysis of your dataset;
    * Parametrized train and inference .py files for the NER model;
    * Parametrized train and inference .py files for the Image Classification model;
    * Python script for the entire pipeline that takes 2 inputs (text and image) and provides
    1 boolean value as an output.


### Completing the task:
1) The animals10 dataset for image classification was taken from Kaggle (https://www.kaggle.com/datasets/alessiocorrado99/animals10/data) and moved to the Task2/animals10/raw-img folder. It contains 10 folders with images for 10 animal species. The animal species shown in the dataset are dog, horse, elephant, butterfly, chicken, cat, cow, sheep, spider, and squirrel.
2) EDA_dataset.ipynb - Jupyter notebook with exploratory data analysis of the animals10 dataset.
3) image_train.py and image_inference.py - parameterized .py files for training and inference for the image classification model. To train the model on own dataset I used the architecture of the pre-trained model - resnet50.
4) ner_train.py and ner_inference.py - parameterized .py files for training and inference for the NER model. To train the model on own text dataset, I used the model weights from bert-base-uncased.
5) pipeline.py - python script for the entire pipeline.
6) test_images - folder with images to test the trained cnn model.
7) confusion_matrix.png and loss_plot.png - to evaluate trained cnn model accuracy.
8) CNN_model.pth and ner_model - models for image classsification and text processing, respectively. The main code for models training and models usage was written using the pytorch library. 



### Usage example:
First, let's navigate to the Task 2 folder:
>cd Task2

To train the CNN model:
> python image_train.py --output_path ./CNN_model.pth

To use the trained CNN model:
> python image_inference.py --model_path CNN_model.pth --image_path ./test_images/butterfly.jpg

To train the ner model:
> python ner_train.py --epochs 5 --num_samples 500 --batch_size 32 --output_dir ./ner_model

To use the trained ner model:
> python ner_inference.py --model_dir ./ner_model --text "Horse is running across the field."

To use main pipeline file:
> python pipeline.py "Dog is running across the field." ./test_images/dog.jpg