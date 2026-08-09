# Deepfake-video-detection
DeepFake Video Detection Using Vision Transformers

What is this project?
This project detects fake videos (deepfakes) by analyzing facial movements like eye blinks and nose motions. It uses Vision Transformers and Temporal Attention to tell real videos from fake ones.

Accuracy achieved: 84% on videos the model has never seen before.

---
How It Works
1. Extract faces from each video frame using MTCNN
2. Check face quality (sharpness, position, size)
3. Create 10-frame sequences from each video
4. Extract features using a pre-trained ViT-Large model (frozen)
5. Analyze temporal patterns using a Transformer
6. Classify as REAL or FAKE

---
Dataset
Used Deep Fake Detection (DFD) dataset from Kaggle:
Type Videos    Used Samples     Extracted
Original           200           2,400
DeepFakes          200            800
Face2Face          200            800
FaceShifter        200            800
Total              800           4,800

---
Models
Two models were compared:
Model    Layers         Method           Accuracy
Model 1    2        CLS Token only         84.0% ✅
Model 2    3       CLS + Mean Pooling      83.4%

Model 1 was selected as the final system because it provided the best balance of Precision (89.5%) and F1-Score (84.7%).

---
Files in This Repository
File                                                 Purpose
preprocessing_video.py             Process videos, extract faces, save as TFRecord
model_1.py                                Model 1 (2 Layers + CLS Token)
model_2.py                                Model 2 (3 Layers + CLS + Mean Pooling)
interface.py                                 Upload and detect fake videos

---
Requirements
pip install tensorflow==2.19.0
pip install keras==3.10.0
pip install transformers==4.57.6
pip install opencv-python numpy matplotlib mtcnn scikit-learn
pip install ipywidgets pillow pandas

How to Use
Step 1: Preprocess Videos
python preprocessing_video.py
Update these paths in the code:
· original_folder = path to your videos
· OUTPUT_TFRECORD = where to save processed data

Step 2: Train Model
python model_1.py
or
python model_2.py

Step 3: Run Detection Interface
python interface.py
Then upload a video and click "Analyze".

---
Results

Model 1    Performance
Accuracy:    84.0%
Precision:   89.5%
Recall:      80.3%
F1-Score:    84.7%
`
Why Model 1 is Better

· Higher accuracy
· Higher precision (fewer false alarms)
· Better F1-Score (balanced performance)

---
Limitations
· Requires GPU for training
· Limited to ~12GB RAM
· Trained only on DFD dataset
· May not generalize to all types of deepfakes

---
Author

· Eng. Majd Almohsen

Homs University, Syria
Academic Year: 2025-2026
