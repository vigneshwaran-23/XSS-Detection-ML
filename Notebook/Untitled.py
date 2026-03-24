#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd


# In[2]:


import matplotlib.pyplot as plt


# In[3]:


import seaborn as sns


# In[4]:


import matplotlib.pyplot as plt


# In[5]:


import re


# In[6]:


from sklearn.feature_extraction.text import TfidfVectorizer


# In[7]:


import numpy as np


# In[8]:


from sklearn.model_selection import train_test_split


# In[9]:


from sklearn.preprocessing import StandardScaler


# In[10]:


from sklearn.svm import SVC


# In[11]:


from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# In[12]:


from xgboost import XGBClassifier


# In[13]:


from lightgbm import LGBMClassifier


# In[14]:


from catboost import CatBoostClassifier


# In[15]:


from sklearn.metrics import classification_report


# In[16]:


from sklearn.ensemble import VotingClassifier


# In[ ]:





# In[17]:


df = pd.read_csv("../Dataset/XSS_dataset.csv")


# In[18]:


df = df.rename(columns={"Sentence": "payload", "Label": "label"})


# In[19]:


print("<b>Dataset Shape:</b>", df.shape)
print("<b>Columns:</b>", df.columns.tolist())
print("<b>Missing Values:</b>\n", df.isnull().sum())
print("<b>Data Types:</b>\n", df.dtypes)


# In[20]:


df.head()


# In[21]:


df.sample(10)


# In[22]:


df['label'].value_counts().plot(kind='bar')
plt.show()


# In[23]:


df['label'].value_counts(normalize=True)


# In[24]:


df['payload_length'] = df['payload'].astype(str).apply(len)
df['payload_length'].describe()


# In[25]:


sns.histplot(df['payload_length'], kde=True)
plt.show()


# In[26]:


df['payload'] = df['payload'].astype(str).str.lower()
df.head()


# In[27]:


df['payload'] = df['payload'].apply(lambda x: re.sub(r'http\S+|www\S+', '', x))
df.head()


# In[28]:


df['payload'] = df['payload'].apply(lambda x: re.sub(r'[^a-zA-Z0-9<>/="\' ]', ' ', x))
df.head()


# In[29]:


df['payload'] = df['payload'].apply(lambda x: re.sub(r'\s+', ' ', x).strip())
df.head()


# In[30]:


df = df.drop_duplicates(subset=['payload']).reset_index(drop=True)
df.shape


# In[31]:


df['payload_length'] = df['payload'].apply(len)
df[['payload_length']].head()


# In[32]:


df['script_count'] = df['payload'].apply(lambda x: x.count("<script"))
df[['script_count']].head()


# In[33]:


df['event_count'] = df['payload'].apply(lambda x: len(re.findall(r'on\w+', x)))
df[['event_count']].head()


# In[34]:


df['special_char_count'] = df['payload'].apply(lambda x: len(re.findall(r'[<>=/"]', x)))
df[['special_char_count']].head()


# In[35]:


tfidf = TfidfVectorizer(max_features=100)
X_tfidf = tfidf.fit_transform(df['payload'])

X_tfidf.shape


# In[36]:


X_basic = df[['payload_length','script_count','event_count','special_char_count']].values

X = np.hstack((X_basic, X_tfidf.toarray()))

y = df['label'].values

X.shape, y.shape


# In[37]:


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

X_train.shape, X_test.shape


# In[38]:


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# In[39]:


model = SVC(kernel='linear')

model.fit(X_train, y_train)


# In[40]:


y_pred = model.predict(X_test)


# In[41]:


accuracy_score(y_test, y_pred), precision_score(y_test, y_pred), recall_score(y_test, y_pred), f1_score(y_test, y_pred)


# In[42]:


model_xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')


# In[43]:


model_lgb = LGBMClassifier()


# In[44]:


model_cat = CatBoostClassifier(verbose=0)


# In[45]:


model_xgb.fit(X_train, y_train)


# In[46]:


model_lgb.fit(X_train, y_train)


# In[47]:


model_cat.fit(X_train, y_train)


# In[48]:


pred_xgb = model_xgb.predict(X_test)


# In[49]:


pred_lgb = model_lgb.predict(X_test)


# In[50]:


pred_cat = model_cat.predict(X_test)


# In[51]:


def CAXF_LCCDE_Ensemble(X_test):
    prob_xgb = model_xgb.predict_proba(X_test)
    prob_lgb = model_lgb.predict_proba(X_test)
    prob_cat = model_cat.predict_proba(X_test)

    avg_prob = (prob_xgb + prob_lgb + prob_cat) / 3
    return np.argmax(avg_prob, axis=1)


# In[52]:


y_pred_caxf = CAXF_LCCDE_Ensemble(X_test)


# In[53]:


metrics = {}


# In[54]:


def evaluate(name, y_true, y_pred):
    metrics[name] = [
        accuracy_score(y_true, y_pred),
        precision_score(y_true, y_pred),
        recall_score(y_true, y_pred),
        f1_score(y_true, y_pred)
    ]


# In[55]:


evaluate("XGBoost", y_test, pred_xgb)


# In[56]:


evaluate("LightGBM", y_test, pred_lgb)


# In[57]:


evaluate("CatBoost", y_test, pred_cat)


# In[58]:


evaluate("CAXF_LCCDE", y_test, y_pred_caxf)


# In[59]:


hybrid_model = VotingClassifier(
    estimators=[
        ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='logloss')),
        ('lgb', LGBMClassifier()),
        ('cat', CatBoostClassifier(verbose=0))
    ],
    voting='soft'
)


# In[60]:


hybrid_model.fit(X_train, y_train)


# In[61]:


y_pred_hybrid = hybrid_model.predict(X_test)


# In[62]:


evaluate("Hybrid_Model", y_test, y_pred_hybrid)


# In[63]:


names = list(metrics.keys())


# In[64]:


accuracy = [metrics[k][0] for k in names]


# In[65]:


precision = [metrics[k][1] for k in names]


# In[66]:


recall = [metrics[k][2] for k in names]


# In[67]:


f1 = [metrics[k][3] for k in names]


# In[68]:


x = np.arange(len(names))


# In[69]:


plt.figure()
plt.plot(x, accuracy, marker='o')
plt.plot(x, precision, marker='o')
plt.plot(x, recall, marker='o')
plt.plot(x, f1, marker='o')

plt.xticks(x, names)
plt.legend(['Accuracy','Precision','Recall','F1'])
plt.show()


# In[ ]:




