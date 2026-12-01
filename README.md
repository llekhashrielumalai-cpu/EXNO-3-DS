## EXNO-3-DS

# AIM:
To read the given data and perform Feature Encoding and Transformation process and save the data to a file.

# ALGORITHM:
STEP 1:Read the given Data.
STEP 2:Clean the Data Set using Data Cleaning Process.
STEP 3:Apply Feature Encoding for the feature in the data set.
STEP 4:Apply Feature Transformation for the feature in the data set.
STEP 5:Save the data to the file.

# FEATURE ENCODING:
1. Ordinal Encoding
An ordinal encoding involves mapping each unique label to an integer value. This type of encoding is really only appropriate if there is a known relationship between the categories. This relationship does exist for some of the variables in our dataset, and ideally, this should be harnessed when preparing the data.
2. Label Encoding
Label encoding is a simple and straight forward approach. This converts each value in a categorical column into a numerical value. Each value in a categorical column is called Label.
3. Binary Encoding
Binary encoding converts a category into binary digits. Each binary digit creates one feature column. If there are n unique categories, then binary encoding results in the only log(base 2)ⁿ features.
4. One Hot Encoding
We use this categorical data encoding technique when the features are nominal(do not have any order). In one hot encoding, for each level of a categorical feature, we create a new variable. Each category is mapped with a binary variable containing either 0 or 1. Here, 0 represents the absence, and 1 represents the presence of that category.

# Methods Used for Data Transformation:
  # 1. FUNCTION TRANSFORMATION
• Log Transformation
• Reciprocal Transformation
• Square Root Transformation
• Square Transformation
  # 2. POWER TRANSFORMATION
• Boxcox method
• Yeojohnson method

# CODING AND OUTPUT:
       # INCLUDE YOUR CODING AND OUTPUT SCREENSHOTS HERE
```
# FEATURE TRANSFORMATION - TITANIC DATASET

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from scipy import stats
from sklearn.preprocessing import PowerTransformer

# Step 2: Load Dataset
data = sns.load_dataset('titanic')

# Step 3: Check Fare Column
print("Fare Information:\n", data['fare'].describe())
print("Missing Values:", data['fare'].isnull().sum())
print("Zero Values:", (data['fare'] == 0).sum())

# Step 4: Store Original Fare
fare_data = pd.DataFrame()
fare_data['fare'] = data['fare']

# Step 5: Feature Transformations
fare_data['log_fare'] = np.log1p(data['fare'])

fare_data['reciprocal_fare'] = np.where(
    data['fare'] > 0, 1 / data['fare'], np.nan
)

fare_data['sqrt_fare'] = np.sqrt(data['fare'])

fare_data['square_fare'] = np.square(data['fare'])

positive_fare = data['fare'] > 0

fare_data['boxcox_fare'] = np.nan

fare_data.loc[positive_fare, 'boxcox_fare'] = stats.boxcox(
    data.loc[positive_fare, 'fare']
)[0]

pt = PowerTransformer(method='yeo-johnson')

fare_data['yeojohnson_fare'] = pt.fit_transform(
    data[['fare']]
)

# Step 6: Display All Values in One DataFrame
print("\nTransformed Fare Data:")
print(fare_data.head(10))

# Step 7: Visualize All Transformations in One Graph
fare_data.plot(
    kind='hist',
    bins=30,
    alpha=0.5,
    figsize=(12, 6),
    title='Comparison of Fare Transformations'
)

plt.xlabel('Fare Values')
plt.ylabel('Frequency')
plt.show()

# Step 8: Compare Skewness
print("\nSkewness Comparison:")
print(fare_data.skew())
```
<img width="480" height="334" alt="image" src="https://github.com/user-attachments/assets/b9ad51b6-4183-47d9-8d8a-fdc49ccd8953" />
<img width="580" height="299" alt="image" src="https://github.com/user-attachments/assets/83da2c88-21df-46c5-bbe7-1fb8d9d4ffbe" />
<img width="130" height="95" alt="image" src="https://github.com/user-attachments/assets/3d3288ef-854e-4e19-8f70-c681ad01e21f" />
```
# FEATURE ENCODING - TITANIC DATASET

# Step 1: Import Libraries
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

# Step 2: Load Dataset
data = sns.load_dataset('titanic')

# Rename sex column as gender
data.rename(columns={'sex': 'gender'}, inplace=True)

# Step 3: Create a Copy
encoded_data = data.copy()

# Step 4: Label Encoding
le = LabelEncoder()
encoded_data['gender_label'] = le.fit_transform(encoded_data['gender'])

# Step 5: Ordinal Encoding
oe = OrdinalEncoder(categories=[[1, 2, 3]])
encoded_data['pclass_ordinal'] = oe.fit_transform(encoded_data[['pclass']])

# Step 6: One-Hot Encoding
onehot = pd.get_dummies(encoded_data['embarked'], prefix='embarked', dtype=int)
encoded_data = pd.concat([encoded_data, onehot], axis=1)

# Step 7: Binary Encoding
gender_num = encoded_data['gender'].map({'female': 1, 'male': 2})
encoded_data['gender_binary'] = gender_num.apply(lambda x: format(x, '02b'))

# Step 8: Frequency Encoding
freq = encoded_data['embarked'].value_counts(normalize=True)
encoded_data['embarked_frequency'] = encoded_data['embarked'].map(freq)

# Step 9: Target Encoding
target = encoded_data.groupby('gender')['survived'].mean()
encoded_data['gender_target'] = encoded_data['gender'].map(target)

# Step 10: Count Encoding
count = encoded_data['embarked'].value_counts()
encoded_data['embarked_count'] = encoded_data['embarked'].map(count)

# Step 11: Display Results
print("\nOriginal and Encoded Features:")
print(encoded_data[
    ['gender', 'gender_label', 'gender_binary',
     'pclass', 'pclass_ordinal',
     'embarked', 'embarked_C', 'embarked_Q', 'embarked_S',
     'embarked_frequency', 'embarked_count', 'gender_target']
].head(10))

# Step 12: Save Dataset
encoded_data.to_csv('titanic_encoded.csv', index=False)

print("\nEncoded Dataset Saved Successfully!")
```
<img width="309" height="321" alt="image" src="https://github.com/user-attachments/assets/1c10f7c8-f5bf-4db4-a43d-9ad69008de0e" />

# RESULT:
      performing Feature Encoding and Transformation process and save the data to a file completed successfully

       
