Spam Detection using Machine Learning and NLP
Overview

This project implements a Spam Detection System using Machine Learning and Natural Language Processing (NLP).
The system analyzes SMS messages and predicts whether a message is Spam or Not Spam (Ham).

The project is built step by step, starting from loading a real dataset, cleaning text data, converting text into numerical form, training a machine learning model, evaluating its performance, and finally predicting spam for real user input.

Problem Statement

Spam messages create inconvenience and can lead to fraud.
The goal of this project is to automatically classify SMS messages as Spam or Not Spam using machine learning techniques instead of manually defined rules.

Type of Machine Learning

Supervised Learning

Classification Problem

Binary Classification

Spam

Ham (Not Spam)

Dataset Description

Dataset Name: SMS Spam Collection Dataset

Source: Kaggle

Dataset Columns

v1 → Label (Spam / Not Spam)

v2 → SMS message text

Only these two columns are used. All other unnecessary columns are removed during data cleaning.

Libraries and Tools Used

Python

Pandas

Scikit-learn

Natural Language Processing (NLP)

Step-by-Step Project Explanation
1. Loading the Dataset

The dataset is loaded using Pandas.
latin-1 encoding is used to correctly read SMS messages containing special characters.

This step converts the CSV file into a DataFrame so that it can be processed.

2. Data Cleaning

Unnecessary columns are removed

Columns are renamed for better readability:

label for spam/ham

message for SMS text

Distribution of spam and ham messages is checked

This ensures that only meaningful data is passed to the machine learning model.

3. NLP Preprocessing

Machine learning models cannot understand raw text, so text preprocessing is required.

The following preprocessing steps are applied:

a) Lowercasing

All messages are converted to lowercase to maintain consistency.

Example:

FREE Win Money
→ free win money

b) Removing Punctuation

All punctuation symbols are removed because they do not add meaning for spam detection.

Example:

win!!! free money.
→ win free money

4. Feature Extraction (Text to Numbers)

Text data is converted into numerical format using CountVectorizer.

CountVectorizer implements the Bag of Words technique

It creates a vocabulary of unique words

Each message is represented as a numerical vector based on word frequency

This step allows the machine learning model to process text data.

5. Train-Test Split

The dataset is split into:

80% training data

20% testing data

This ensures that the model is evaluated on unseen data and does not simply memorize the training examples.

6. Model Training

The Multinomial Naive Bayes algorithm is used.

Reasons for choosing this model:

Works very well for text classification

Efficient and fast

Commonly used in real-world spam detection systems

The model is trained using the training dataset.

7. Model Evaluation

The trained model is evaluated using Accuracy Score.

Accuracy measures how many predictions are correct compared to actual labels.

Example output:

Model Accuracy: 0.96


This means the model correctly classifies 96 out of 100 messages.

8. Real-Life Prediction

After training, the model can predict spam for new user input.

Steps:

User enters a message

Message is converted to lowercase

Punctuation is removed

Text is converted into a vector using the same CountVectorizer

Model predicts Spam or Not Spam

Example:

Input: Win a free prize now
Output: Message is Spam