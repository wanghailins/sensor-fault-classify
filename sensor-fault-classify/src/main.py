import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, classification_report

# 读取csv，路径就是data文件夹里的sensor.csv
df = pd.read_csv("../data/sensor.csv")
df = df.drop(["Product ID","Type"],axis=1)

# 查看基础信息
print("数据形状（行数，列数）：", df.shape)
print("====字段信息====")
print(df.info())
print("====统计信息====")
print(df.describe())
print("====故障/正常数量====")
print(df["Machine failure"].value_counts())



# 1. 删除完全重复的行
df = df.drop_duplicates()

# 2. 查看哪些列有缺失值
print("缺失值统计：")
print(df.isnull().sum())
# 这个数据集没有缺失值，所以这里输出都是0；如果以后别的数据有缺失，就用下面这行填充
# df = df.fillna(df.median())

# 3. 画箱线图，看异常值，图片保存到output/pics
plt.figure(figsize=(12,6))
# 去掉标签列，只拿特征画图
feature_cols = df.drop(["Machine failure"], axis=1).columns
sns.boxplot(data=df[feature_cols])
plt.savefig("../output/pics/box.png")
plt.close()

# 4. 相关性热力图，看特征之间是不是高度相关
corr = df.corr()
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=False, cmap="coolwarm")
plt.savefig("../output/pics/corr.png")
plt.close()



# X是所有输入特征，y是我们要预测的目标：机器是否故障
X = df.drop("Machine failure", axis=1)
y = df["Machine failure"]

# 划分：80%用来训练模型，20%留着最后测试
# stratify=y：保证训练集、测试集里面故障样本比例一样
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 标准化：把所有特征缩放到同一个尺度，SVM、逻辑回归很依赖这个
scaler = StandardScaler()
# 只拿训练集去学习缩放规则！！不能拿全部数据
X_train_scaled = scaler.fit_transform(X_train)
# 测试集只按照训练集学到的规则去转换
X_test_scaled = scaler.transform(X_test)



# 初始化模型
gnb = GaussianNB()
# 拿训练数据喂给模型学习
gnb.fit(X_train_scaled, y_train)
# 让模型预测测试集
y_pred_gnb = gnb.predict(X_test_scaled)

# 打印评估指标
print("====朴素贝叶斯 结果====")
print(classification_report(y_test, y_pred_gnb))
# 混淆矩阵
cm_gnb = confusion_matrix(y_test, y_pred_gnb)
plt.figure()
sns.heatmap(cm_gnb, annot=True, fmt="d")
plt.title("Naive Bayes Confusion Matrix")
plt.savefig("../output/pics/cm_gnb.png")
plt.close()



lr = LogisticRegression(max_iter=1000, C=1.0)
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

print("====逻辑回归 结果====")
print(classification_report(y_test, y_pred_lr))

cm_lr = confusion_matrix(y_test, y_pred_lr)
plt.figure()
sns.heatmap(cm_lr, annot=True, fmt="d")
plt.title("Logistic Regression Confusion Matrix")
plt.savefig("../output/pics/cm_lr.png")
plt.close()

# 提取系数，看哪些特征对故障影响最大
coef = pd.Series(lr.coef_[0], index=X.columns)
coef.sort_values().plot(kind="barh", figsize=(8,6))
plt.savefig("../output/pics/lr_coef.png")
plt.close()



svm_rbf = SVC(kernel="rbf", C=1.0, gamma="scale")
svm_rbf.fit(X_train_scaled, y_train)
y_pred_svm = svm_rbf.predict(X_test_scaled)

print("====SVM(RBF核) 结果====")
print(classification_report(y_test, y_pred_svm))

cm_svm = confusion_matrix(y_test, y_pred_svm)
plt.figure()
sns.heatmap(cm_svm, annot=True, fmt="d")
plt.title("SVM RBF Confusion Matrix")
plt.savefig("../output/pics/cm_svm.png")
plt.close()



models = {
    "朴素贝叶斯": GaussianNB(),
    "逻辑回归": LogisticRegression(max_iter=1000),
    "SVM-RBF": SVC(kernel="rbf")
}
result_list = []
for name, m in models.items():
    cv_score = cross_val_score(m, X_train_scaled, y_train, cv=5, scoring="f1")
    result_list.append({
        "model": name,
        "cv_f1均值": cv_score.mean(),
        "cv_f1波动": cv_score.std()
    })
res_df = pd.DataFrame(result_list)
res_df.to_csv("../output/result.csv", index=False)
print("====交叉验证对比结果====")
print(res_df)
















