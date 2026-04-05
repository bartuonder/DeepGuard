# DeepGuard AI Security System

![DeepGuard Dashboard](img.png)

DeepGuard is a comprehensive, AI-powered security access control system designed to provide robust identity verification and risk assessment through facial recognition, emotion detection, and age estimation.

## 🚀 Key Features

- **Identity Verification:** Implements 1:1 facial recognition using `facenet-pytorch`. It compares live camera input against a stored `reference.jpg` to verify identity with a match percentage.
- **Anomaly & Risk Detection:** Triggers a 'HIGH' risk alert if 'Angry' or 'Fear' emotions are detected using Vision Transformers.
- **Age-Gated Access:** Enforces age restrictions by automatically blocking unauthorized access for individuals estimated to be under 20 years old based on visual analysis.
- **Security Logging:** Maintains an ongoing security audit by persisting all analysis results (timestamp, estimated age, detected emotion, and authorization status) into a `logs.json` file.
- **SOC Dashboard UI/UX:** Features a customized frontend adopting a 'Security Operations Center' (SOC) theme. It provides real-time access status, risk scores, identity match percentages, and a live security audit log table.

## 🛠️ Technologies Stack

- **Backend:** FastAPI, Python
- **Machine Learning & AI:** 
  - PyTorch
  - `facenet-pytorch` (MTCNN for face detection, InceptionResnetV1 for embeddings)
  - Hugging Face Hub (`transformers` pipeline for emotion and age classification)
- **Frontend:** Vanilla HTML, CSS, and JS.

## ⚙️ Installation & Usage

1. **Clone the repository** and open the project directory.

2. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Provide a Reference Image:**
   Place a clear image of the authorized person named `reference.jpg` in the root directory.

4. **Start the Application:**
   Run the FastAPI server using Uvicorn:
   ```bash
   uvicorn main:app --reload
   ```

5. **Access the Dashboard:**
   Open your browser and navigate to [http://127.0.0.1:8000](http://127.0.0.1:8000).

## 📄 Logs
Access events are automatically logged into `logs.json`. You can also view recent logs by accessing the API directly at `/logs`.
