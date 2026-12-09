# Applied AI Solutions for Business and Technology<br>

## Shanmukh Vamsi Vaishnav Pallela<br>

**Applied AI for Business Learning Portfolio - Hands-On Projects**<br>
*A hands-on study of seven machine learning techniques, written up like a short research report.*<br>

---

## Abstract<br>

This portfolio documents seven projects completed in *Applied AI Solutions for Business and Technology*, covering regression, classification, support vector machines, decision trees, dimensionality reduction, artificial neural networks and natural language processing.<br>
Across five datasets, I compared models using cross-validation and held-out test sets, and I judged them with metrics matched to the problem (RMSE, precision, recall, F1, ROC-AUC) instead of accuracy alone.<br>
The main findings were that feature scaling decided whether an SVM converged, that an ensemble of 1,000 weak trees beat a single tuned tree, that PCA sped up one classifier by about 4.4x while slowing another, and that moving a spam filter's decision threshold trades recall for precision in a measurable way.<br>

**Keywords:** machine learning, model evaluation, hyperparameter tuning, ensembles, PCA, neural networks, NLP, spam detection<br>

---

## 1. Projects Completed

Projects completed in this course:<br>

* Project 1 Chapter 1: Machine Learning Review<br>
* Project 2 Chapter 3: Classification<br>
* Project 3 Chapter 5: Support Vector Machines<br>
* Project 4 Chapter 6: Decision Trees<br>
* Project 5 Chapter 8: Dimensionality Reduction<br>
* Project 6 Chapter 10: Artificial Neural Networks<br>
* Project 7: Natural Language Processing<br>

---

## 2. Datasets

| Project | Dataset | Size | Task |
|---------|---------|------|------|
| 1 | California Housing | 20,640 districts | Regression (median house value) |
| 2, 5, 6 | MNIST handwritten digits | 70,000 images (28x28) | Classification and visualization |
| 3 | Wine | 178 samples, 13 features, 3 classes | Multiclass classification |
| 4 | Synthetic moons (`make_moons`) | 10,000 points, noise 0.4 | Binary classification |
| 7 | UCI SMS Spam | 5,574 messages | Binary text classification (ham/spam) |

---

## 3. Methodology

All projects followed the same disciplined workflow:<br>

1. **Split first.** Hold out a test set before any tuning (stratified wherever classes or income bands were uneven).<br>
2. **Preprocess inside pipelines.** Imputation, encoding and scaling were fitted on training data only to avoid leakage.<br>
3. **Start simple, then tune.** Baselines first, then `GridSearchCV` or `RandomizedSearchCV` with cross-validation.<br>
4. **Evaluate on the right metric.** RMSE for regression; confusion matrix, precision, recall, F1 and ROC-AUC for classification.<br>
5. **Check generalization.** Compare training, validation and test results, and keep the best checkpoint.<br>

| Project | Techniques |
|---------|-----------|
| 1 | Stratified split, `ColumnTransformer`, ratio and K-Means features, Linear Regression, Decision Tree, Random Forest, SVR, grid and randomized search, `joblib` |
| 2 | `SGDClassifier`, `DummyClassifier`, cross-validated confusion matrices, ROC curves, Random Forest |
| 3 | `LinearSVC`, RBF `SVC`, `StandardScaler`, `RandomizedSearchCV` |
| 4 | `DecisionTreeClassifier`, `GridSearchCV`, Graphviz tree export, hand-built 1,000-tree ensemble |
| 5 | PCA (95% variance), t-SNE, LLE, MDS, LDA |
| 6 | Keras `Sequential` MLP, exponential learning-rate sweep, `EarlyStopping`, `ModelCheckpoint`, `TensorBoard` |
| 7 | Text normalisation, Treebank tokenizer, stopword filtering, binary Bag-of-Words, Keras network with dropout, threshold analysis, Gradio app |

**Reproducibility:** fixed random seeds throughout (`random_state=42`, and `SEED=99` in the NLP notebook).<br>

---

## 4. Results

### 4.1 Summary of Results

| Project | Best model | Test result |
|---------|-----------|-------------|
| 1. Housing | Tuned Random Forest | RMSE about 41.6k (95% CI roughly 39.6k to 43.8k) |
| 2. Classification | Random Forest "5" detector | F1 0.927, ROC-AUC 0.998 |
| 3. SVM | Tuned RBF SVC | 97.8% test (99.3% cross-validation) |
| 4. Decision Trees | 1,000-tree majority vote | 87.3% (single tuned tree 85.95%) |
| 5. Dimensionality Reduction | PCA + SGDClassifier | 89.59% accuracy, about 4.4x faster |
| 6. Neural Network | Keras MLP 784-300-100-10 | 97.50% accuracy (loss 0.084) |
| 7. NLP | Dense 128-64-1 with dropout | 98.48% accuracy, spam F1 0.94 |

### 4.2 Classification Metrics from Confusion Matrices (Project 2)

For a detector, precision, recall and F1 are computed from the confusion matrix:<br>

$$\text{Precision}=\frac{TP}{TP+FP},\qquad \text{Recall}=\frac{TP}{TP+FN},\qquad F_1=\frac{2\cdot P\cdot R}{P+R}$$

| Detector | TN | FP | FN | TP | Precision | Recall | F1 | ROC-AUC |
|----------|----|----|----|----|-----------|--------|----|---------|
| Digit 5 (SGD) | 53,892 | 687 | 1,891 | 3,530 | 0.837 | 0.651 | 0.733 | 0.960 |
| Digit 3 (SGD) | 53,477 | 392 | 2,113 | 4,018 | 0.911 | 0.655 | 0.762 | 0.960 |

A worked example for digit 5: 3,530 / (3,530 + 687) = 0.837 precision, and 3,530 / (3,530 + 1,891) = 0.651 recall. A baseline that never predicts the target digit is already about 90% accurate, which is why accuracy alone was not trusted.<br>

### 4.3 Effect of PCA on Training Cost (Project 5)

| Classifier | Time before PCA | Time after PCA | Accuracy before | Accuracy after |
|------------|-----------------|----------------|-----------------|----------------|
| Random Forest | 1 min 12 s | 2 min 59 s | 97.05% | 94.88% |
| SGDClassifier | 3 min 8 s | 42.4 s | 87.4% | 89.59% |

For visualization on a 5,000-image subset, t-SNE (about 57 s) produced the clearest digit clusters. PCA (0.28 s), LLE (3.7 s) and LDA (2.0 s) were faster but overlapped, and MDS took about 14.5 minutes without a better result.<br>

### 4.4 Decision-Threshold Analysis for the Spam Filter (Project 7)

The network outputs a spam probability, so I tested how the decision threshold changes behavior on the 1,115-message test set:<br>

| Threshold | Precision | Recall | F1 |
|-----------|-----------|--------|----|
| 0.3 | 0.933 | 0.933 | 0.933 |
| 0.4 | 0.939 | 0.933 | 0.936 |
| 0.5 | 0.952 | 0.933 | 0.942 |
| 0.6 | 0.965 | 0.926 | 0.945 |
| 0.7 | 0.979 | 0.919 | 0.948 |

At the default threshold of 0.5 the confusion matrix was [[959, 7], [10, 139]]: 7 legitimate messages were flagged and 10 spam messages were missed. Raising the threshold to 0.7 increased precision from 0.952 to 0.979 while recall fell only from 0.933 to 0.919, which suits a filter where blocking a real message is the costlier mistake.<br>

---

## 5. Reflection

### What I learned across all modules<br>

The most valuable idea was learning what each metric actually measures. In Project 2, the `SGDClassifier` reached about 95% accuracy, but the confusion matrix showed that the digit-5 detector missed 1,891 real 5s, and that is a recall of only 0.651. Accuracy had hidden a real weakness.<br>
Project 3 showed me that preprocessing can matter more than the algorithm, because an SVM that failed to converge on raw features reached 97.7% after scaling. Project 4 showed that 1,000 weak trees voting together (87.3%) can beat one carefully tuned tree (85.95%).<br>
Project 5 taught me that PCA and t-SNE solve different problems: PCA is a fast linear preprocessing step, while t-SNE is a slow non-linear tool for visualization.<br>
Projects 6 and 7 introduced neural networks. I learned to find a learning rate by sweeping it and choosing half the value where the loss exploded, and to use early stopping and checkpoints so that the best model is kept.<br>

### Skills I developed<br>

* **Data preprocessing:** imputation, encoding, scaling, stratified splitting, number normalisation, tokenization, stopword filtering and Bag-of-Words.<br>
* **Model tuning:** grid search, randomized search, cross-validation, learning-rate search, dropout, early stopping and decision-threshold tuning.<br>
* **Model evaluation:** confusion matrices, precision/recall/F1, ROC-AUC, RMSE with confidence intervals, and training-versus-validation comparisons.<br>
* **Visualization:** decision boundaries, ROC curves, t-SNE and PCA plots, training curves, a probability heatmap of the first 30 test messages, TensorBoard and Graphviz workflow diagrams.<br>
* **Deployment basics:** saving models with `joblib` and building a Gradio web app that scores any message.<br>

### How these projects prepare me for real-world ML tasks<br>

Industry projects reward careful evaluation more than clever algorithms. These projects trained me to prevent data leakage, pick metrics based on the cost of errors, compare against baselines and report uncertainty.<br>
The business applications I analyzed, including credit card fraud detection, customer churn prediction, loan classification, demand forecasting and spam filtering, are exactly the kinds of problems where those habits matter.<br>
The threshold analysis in Project 7 in particular showed me how a technical setting maps to a business trade-off.<br>

---

## 6. Conclusion<br>

Across seven projects, the consistent lesson was that a trustworthy result comes from the process: a clean split, a pipeline without leakage, a metric that fits the problem, and a comparison against a simple baseline.<br>
The measured outcomes were a housing model with a test RMSE of about 41.6k, a tuned SVM at 97.8%, a tree ensemble at 87.3%, a neural network at 97.5% on MNIST, and a spam filter at 98.5% accuracy with an adjustable precision/recall trade-off.<br>

---

## AI Statement

I used **Google Gemini** as a learning aid and coding assistant, and I stayed responsible for running the code, checking the output and writing the conclusions.<br>
In the classification project it helped me develop the Python code for the digit-3 versus not-3 classifier and the evaluation calculations, which let me focus on connecting the confusion matrix to precision, recall and F1. In the SVM project it explained concepts in simpler language and suggested ways to investigate notebook errors.<br>
In the decision tree project it helped me explain my thoughts in my own words, organize the notebook sections and format the write-up, and in the dimensionality reduction project it helped me structure my arguments and turn raw results such as the SGD runtime and the MDS runtime into clear explanations.<br>
In the neural network project it helped me fix notebook errors and get TensorBoard running, and in the NLP project it helped with extras beyond the question, namely the number normalisation and the decision-threshold table, along with code help and explanations for the workflow diagram and the interactive app.<br>
Every suggestion was run and verified in my own notebooks, and I treated the assistant as a tutor and not as a substitute for understanding.<br>

---

## References

* Geron, A. *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*, 3rd ed., O'Reilly Media, 2022. (Course textbook and source of the chapter exercises.)<br>
* Almeida, T. A., Hidalgo, J. M. G., and Yamakami, A. "Contributions to the study of SMS spam filtering: new collection and results." *ACM DocEng*, 2011. (SMS Spam Collection.)<br>
* LeCun, Y., Bottou, L., Bengio, Y., and Haffner, P. "Gradient-based learning applied to document recognition." *Proceedings of the IEEE*, 1998. (MNIST.)<br>
* Pace, R. K., and Barry, R. "Sparse spatial autoregressions." *Statistics and Probability Letters*, 1997. (California Housing.)<br>
* scikit-learn, TensorFlow/Keras, NLTK and Gradio documentation.<br>

---

## Link to the Project Notebooks

All notebooks are in one public Google Drive folder (anyone with the link can view):<br>

* [Link to Project on Google](https://drive.google.com/drive/folders/1AGqQCT_N05snAsZs06HDASdX9roDBwvk?usp=sharing)<br>
