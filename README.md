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
#  FEATURE ENCODING
```
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import seaborn as sns
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.preprocessing import PowerTransformer
data = pd.read_csv('https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv')
print("Fare Information:\n", data['fare'].describe())
print("Missing Values:", data['fare'].isnull().sum())
print("Zero Values:", (data['fare'] == 0).sum())
```


```
fare_data = pd.DataFrame()
fare_data['fare'] = data['fare']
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
print("\nTransformed Fare Data:")
print(fare_data.head(10))
```


```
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
```

```
print("\nSkewness Comparison:")
print(fare_data.skew())
```
<img width="179" height="161" alt="image" src="https://github.com/user-attachments/assets/24fb8502-2497-4e19-b82e-43ce1ba46815" />
<img width="420" height="320" alt="image" src="https://github.com/user-attachments/assets/42ae1c4b-fbe9-40c6-b3c5-37e70e50c502" />
<img width="671" height="329" alt="image" src="https://github.com/user-attachments/assets/b7345fb3-c112-412b-a111-61db75a3815a" />
<img width="141" height="99" alt="image" src="https://github.com/user-attachments/assets/fd4cde75-821f-426f-81e7-e19950c0370b" />

## FEATURE TRANSFORMATION
```
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
data = sns.load_dataset('titanic')
data.rename(columns={'sex': 'gender'}, inplace=True)
encoded_data = data.copy()
le = LabelEncoder()
encoded_data['gender_label'] = le.fit_transform(encoded_data['gender'])
oe = OrdinalEncoder(categories=[[1, 2, 3]])
encoded_data['pclass_ordinal'] = oe.fit_transform(encoded_data[['pclass']])
onehot = pd.get_dummies(encoded_data['embarked'], prefix='embarked', dtype=int)
encoded_data = pd.concat([encoded_data, onehot], axis=1)
gender_num = encoded_data['gender'].map({'female': 1, 'male': 2})
encoded_data['gender_binary'] = gender_num.apply(lambda x: format(x, '02b'))
freq = encoded_data['embarked'].value_counts(normalize=True)
encoded_data['embarked_frequency'] = encoded_data['embarked'].map(freq)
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
```
<img width="584" height="623" alt="image" src="https://github.com/user-attachments/assets/12c7b481-9c63-461a-af36-ce2b8560807a" />
```
# Step 12: Save Dataset
encoded_data.to_csv('titanic_encoded.csv', index=False)

print("\nEncoded Dataset Saved Successfully!")
```

<img width="314" height="36" alt="image" src="https://github.com/user-attachments/assets/b8e3745c-7e73-4141-911a-aaa970d337f1" />

# RESULT:
      performing Feature Encoding and Transformation process and save the data to a file completed successfully

       
