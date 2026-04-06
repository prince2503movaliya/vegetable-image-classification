import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

app = Flask(__name__)

model = load_model("model/vegetable_model.h5")

class_names = np.load("class_names.npy", allow_pickle=True).item()
class_names = {v: k for k, v in class_names.items()}

UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


def predict(img_path):

    img = image.load_img(img_path, target_size=(224,224))
    img = image.img_to_array(img)
    img = img/255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    return class_names[class_index], confidence


@app.route('/', methods=['GET','POST'])
def index():

    prediction = None
    confidence = None
    img_path = None

    if request.method == 'POST':

        file = request.files['file']

        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)

            prediction, confidence = predict(filepath)
            img_path = filepath

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence,
        img_path=img_path
    )


if __name__ == '__main__':
    app.run(debug=True)