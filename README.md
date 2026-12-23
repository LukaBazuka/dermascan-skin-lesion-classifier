# DermaScan: skin-lesion classification with classical ML

MSc thesis project by Luka Ćavar, FERIT Osijek. It compares nine classifiers on benign and malignant skin-lesion images and serves them through a Django REST API and a React frontend.

> **Not a medical device.** This is an educational project. It has no clinical validation and must not be used for diagnosis.

## Results

Trained on 2,109 images and tested on 528 held-out images (288 benign, 240 malignant), using a stratified 80/20 split.

| Model | Accuracy | Recall on malignant | Missed malignant (of 240) |
|---|---|---|---|
| Voting ensemble | 88.1% | 89.2% | 26 |
| SVM | 87.9% | 93.3% | 16 |
| Gradient boosting | 87.7% | 89.2% | 26 |
| Extra trees | 86.9% | 89.6% | 25 |
| Random forest | 86.6% | 87.5% | 30 |
| K-nearest neighbours | 83.7% | 83.3% | 40 |
| Logistic regression | 83.1% | 81.7% | 44 |
| Decision tree | 79.5% | 75.0% | 60 |
| Naive Bayes | 77.8% | 72.5% | 66 |

**What this shows:** the voting ensemble has the best accuracy, but the SVM misses fewer malignant lesions (16 instead of 26) at the cost of more false alarms (48 instead of 37). For a screening task, the SVM may be the better choice.

## Method

1. Images are resized to 64 × 64 and converted to 77 hand-crafted features: RGB and HSV colour statistics, Sobel gradients, a grayscale histogram and grayscale statistics.
2. Features are standardised with statistics from the training set only.
3. Hyperparameters are tuned with 3-fold cross-validation, scored on F1.
4. The ensemble combines random forest, gradient boosting and extra trees with soft voting.

## Known limitations

- The grayscale histogram uses a 0–256 range on images scaled to 0–1, so all pixels fall into the first bin and these 32 features carry no information. Fixing this and retraining is the next step.
- Results come from one train/test split of one dataset.
- The models were compared on the same test set, so the best score is slightly optimistic.
- Resizing to 64 × 64 discards fine texture.

## Stack

Python, scikit-learn, OpenCV, NumPy, Django REST Framework, SQLite, React

## Run it

Tested with Python 3.11. The trained models are included, so no dataset is needed to run the app.

```bash
# Backend: http://localhost:8000
cd backend
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver

# Frontend: http://localhost:3000 (in a second terminal)
cd frontend
npm install
npm start
```

Run the API tests with `python manage.py test` in `backend`.

Uploaded images are stored locally in `backend/media`, which is excluded from Git.

## Retrain the models

The image dataset is not included. Put the images in `podaci/train/benign` and `podaci/train/malignant`, then run:

```bash
cd backend/ml_system
python train_models.py
```

- `simple_ml_engine.py`: training and evaluation code behind the results above
- `results/` and `visualizations/`: metrics, confusion matrices and curves
- `ml_engine.py`: a separate engine with more features, not used for these results
