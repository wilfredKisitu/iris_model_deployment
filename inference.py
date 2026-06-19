from fastapi import FastAPI
from contextlib import asynccontextmanager
from pydantic import BaseModel, Field
import uvicorn
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')


FEATURE_NAMES = ['sepal length (cm)','sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
TARGET_NAMES  = ['setosa', 'versicolor', 'virginica']
SOURCE_PATH = 'iris_classifier.joblib'

class InputSchema(BaseModel):
    sepal_length: float = Field(le=7.9)
    sepal_width: float = Field(le=4.4)
    petal_length: float = Field(le=6.9)
    petal_width: float = Field(le=2.5)


class PredictionSchema(BaseModel):
    prediction: str


def transform_X(input:InputSchema):
    # x_in = [1.2, 1.3, 4.5, 6.5] shape -> (4, ), Reshape -> (1, 4) [[1.2, 1.3,4.5, 6.5]]
    x_in = np.array([
        input.sepal_length,
        input.sepal_width,
        input.petal_length,
        input.petal_width
    ]).reshape(1, -1)
    # create a dummy point [[1.2, .1.3, 4.5, 6.5]]
    x_dummy = np.zeros((len(FEATURE_NAMES))).reshape(1, -1)
    v_stack = np.vstack([x_in, x_dummy])

    input_df = pd.DataFrame(data=v_stack, columns=FEATURE_NAMES)
    return input_df

def make_prediction(input: InputSchema):
    input_df = transform_X(input)
    loaded_pipeline = joblib.load(SOURCE_PATH)
    predicted_index = loaded_pipeline.predict(input_df)[0]
    return TARGET_NAMES[predicted_index]

classifier = {}
@asynccontextmanager
async def lifespan(app: FastAPI):
    classifier['full_pipeline'] = make_prediction
    yield
    classifier.clear()

app = FastAPI(lifespan=lifespan)

@app.get('/')
def purpose():
    return  {
        'purpose': 'Iris Prediction server'
    }

@app.post('/predict', response_model=PredictionSchema)
def predict(input: InputSchema):
    predicted_class = classifier['full_pipeline'](input)
    return  {
        'prediction': predicted_class
    }

if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8080)
