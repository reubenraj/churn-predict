import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils import resample
import joblib

df = pd.read_csv('data/churn_training_data.csv')


# Drop the 'customer_id' column as it is not useful for prediction
df = df.drop(columns=['customer_id'])

le_plan = LabelEncoder()
le_size = LabelEncoder()

df['subscription_plan'] = le_plan.fit_transform(df['subscription_plan'])
df['company_size'] = le_size.fit_transform(df['company_size'])

#Resample the dataset to address class imbalance
df_majority = df[df['churned'] == 0]
df_minority = df[df['churned'] == 1]

df_minority_upsampled = resample(df_minority, replace=True, n_samples=len(df_majority), random_state=42)

df = pd.concat([df_majority, df_minority_upsampled])

X= df.drop(columns=['churned'])
y= df['churned']


X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)


#Evaluating the model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test,y_pred)

class_report = classification_report(y_test,y_pred,target_names=['Not Churned', 'Churned'])

conf_matrix = confusion_matrix(y_test,y_pred)

#Save the model and label encoders
joblib.dump(model, 'model/churn_model.joblib')
joblib.dump(le_plan, 'model/label_encoder_plan.joblib')
joblib.dump(le_size, 'model/label_encoder_size.joblib')

print("Model saved successfully! ✅")
print("Encoders saved successfully! ✅")



