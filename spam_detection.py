import pandas as pd
import string
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score



# 1.LOAD DATASET

data = pd.read_csv('spam.csv', encoding='latin-1')
## latin-1 supports extended characters
## Used widely for SMS/email datasets
## Industry-standard fix

# Show first 5 rows
print(data.head())

# Print dataset info
print(data.info())

# v1->label(Spam/not spam)
# v2->sms message(input)



# 2.DATA CLEANING

# Keep only useful columns (remove unnecessary columns)
data = data[['v1', 'v2']]

# Rename columns for clarity
data.columns = ['label', 'message']

# Check cleaned data
print(data.head())

# Check how many spam and ham messages
print(data['label'].value_counts())



# 3.NLP PREPROCESSING

## IMPORTANT RULE
## ML models cannot understand text
## ML models understand numbers only
## STEP: TEXT CLEANING (LOWERCASE)

data['message'] = data['message'].str.lower()
print(data['message'].head())


# STEP: REMOVE PUNCTUATION
# Function to remove punctuation
def remove_punctuation(text):
    return text.translate(str.maketrans("", "", string.punctuation))

# Apply punctuation removal [!@#$%^&*.]
data['message'] = data['message'].apply(remove_punctuation)

# Check result
print("After punctuation:")
print(data['message'].head())


# 4.FEATURE EXTRACTION (TEXT → NUMBERS)

vectorizer = CountVectorizer()

# Convert text data into numerical vectors
x = vectorizer.fit_transform(data['message'])

# Output labels (spam / ham)
y = data['label']

# Shape of feature matrix
print(x.shape)



# 5.TRAIN–TEST SPLIT

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

## test_size = 0.2
## 80% data → training
## 20% data → testing
## random_state = 42
## Ensures same split every time (reproducibility)



# 6.MODEL TRAINING

# Create Naive Bayes model
model = MultinomialNB()
# Creating a spam-detection brain

# Train the model
model.fit(x_train, y_train)
# Computer learns from these examples



# 7.MODEL EVALUATION

# Predict on test data
y_pred = model.predict(x_test)
## Computer predicts spam / not spam
## Only for unseen (test) data

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
## y_test  -> actual answers
## y_pred  -> predicted answers

print(f"\nModel Accuracy: {accuracy:.2f}")



# 7.REAL-LIFE PREDICTION

user_message = input("Enter the message to check spam or not: ")

# Apply same preprocessing as training data
user_message = user_message.lower()
user_message = remove_punctuation(user_message)

# Convert user message to vector
user_vector = vectorizer.transform([user_message])

# Predict result
prediction = model.predict(user_vector)

# Display result
if prediction[0] == "spam":
    print("Message is Spam")
else:
    print("Message is Not Spam")

#You type a message
##
##Example:
##
##Congratulations! You won free money
##
##2️⃣ We clean it
##
##Lowercase
##
##Remove punctuation
##(same as training — VERY IMPORTANT)
##Convert text → numbers
##
##Using same CountVectorizer
##
##4️⃣ Model predicts
##
##spam or ham
##
##🧪 TRY THESE EXAMPLES
##🔴 Try spam:Convert text → numbers
##
##Using same CountVectorizer
##
##4️⃣ Model predicts
##
##spam or ham
##
##🧪 TRY THESE EXAMPLES
##🔴 Try spam:
##Win a free prize now!!!
##
##🟢 Try normal:
##Hi, are we meeting tomorrow?
##
##
##REAL Spam Detection Model with:
##
##✔ Real dataset
##✔ Real NLP preprocessing
##✔ Real vectorization
##✔ Real ML model
##✔ Real accuracy
##✔ Real-life prediction
##
##This is internship-level work 👏👏👏
##
