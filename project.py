import gradio as gr
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from skimage.filters import gabor
from sklearn.cluster import KMeans

def detect_ore(image):

    img = cv2.resize(image,(256,256))
    gray = cv2.cvtColor(img,cv2.COLOR_RGB2GRAY)

    radius,n_points = 3,24
    lbp = local_binary_pattern(gray,n_points,radius,method="uniform")

    filt_real,_ = gabor(gray,frequency=0.6)

    features = np.dstack([gray,lbp,filt_real])
    features_flat = features.reshape((-1,3))

    kmeans = KMeans(n_clusters=2,random_state=42,n_init=10)
    labels = kmeans.fit_predict(features_flat)

    mask = labels.reshape(gray.shape)

    cluster_means=[gray[mask==i].mean() for i in range(2)]
    ore_cluster=np.argmin(cluster_means)

    ore_mask=(mask==ore_cluster).astype("uint8")

    ore_percentage=(ore_mask.sum()/ore_mask.size)*100

    return ore_mask, f"Ore Percentage: {ore_percentage:.2f}%"

demo = gr.Interface(
    fn=detect_ore,
    inputs=gr.Image(),
    outputs=[gr.Image(),gr.Text()],
    title="Ore Detection System"
)

demo.launch()