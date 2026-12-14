from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import silhouette_score
from skimage.feature import hog


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "part_b_images" / "models" / "part_b"
SPLIT_FILE = ROOT / "part_b_images" / "processed" / "splits" / "splits.npz"
DEMO_DIR = ROOT / "gui" / "examples" / "images"
DEMO_IMAGES = {
    "forest": ["20056.jpg", "20062.jpg", "20082.jpg"],
    "glacier": ["20059.jpg", "20111.jpg", "20142.jpg"],
    "mountain": ["20058.jpg", "20123.jpg", "20144.jpg"],
    "sea": ["20072.jpg", "20077.jpg", "20081.jpg"],
    "street": ["20069.jpg", "20079.jpg", "20080.jpg"],
}
FILES = {
    "preprocessor": "preprocessor.joblib",
    "knn": "knn_classifier.joblib",
    "logreg": "logistic_regression.joblib",
    "kmeans": "kmeans_clustering.joblib",
    "classes": "class_names.json",
    "results": "tuning_results.json",
    "cluster_results": "kmeans_results.json",
}


@st.cache_resource
def load_models():
    missing = [name for name, filename in FILES.items() if not (MODEL_DIR / filename).is_file()]
    if missing or not SPLIT_FILE.is_file():
        raise FileNotFoundError(f"Image model or test-split files are missing: {missing or [SPLIT_FILE]}")
    models = {
        name: joblib.load(MODEL_DIR / filename)
        for name, filename in FILES.items()
        if name not in {"classes", "results", "cluster_results"}
    }
    for key in ("classes", "results", "cluster_results"):
        with (MODEL_DIR / FILES[key]).open(encoding="utf-8") as file:
            models[key] = json.load(file)
    with np.load(SPLIT_FILE) as split:
        models["test_X"] = split["Xte"].copy()
        models["test_y"] = split["yte"].copy()
        models["train_X"] = split["Xtr"].copy()
        models["train_y"] = split["ytr"].copy()
    return models


def extract_features(image, preprocessor):
    # Images are resized to the saved fixed size and normalized to [0, 1].
    arr = np.asarray(
        image.convert("RGB").resize(tuple(preprocessor["img_size"])), dtype=np.float32
    ) / 255.0
    hog_features = hog(
        arr.mean(axis=2), orientations=9, pixels_per_cell=(16, 16),
        cells_per_block=(2, 2), block_norm="L2-Hys",
    )
    hist = np.concatenate([
        np.histogram(arr[:, :, channel], bins=16, range=(0, 1))[0]
        for channel in range(3)
    ]).astype(np.float32)
    features = np.concatenate([hog_features, hist / (hist.sum() + 1e-8)]).reshape(1, -1)
    return preprocessor["pca"].transform(preprocessor["scaler"].transform(features))


def predict_image(image, models):
    X = extract_features(image, models["preprocessor"])
    output = {}
    for name in ("knn", "logreg"):
        model = models[name]
        pred = model.predict(X)[0]
        probs = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
        output[name] = {
            "label": models["classes"][int(pred)],
            "confidence": float(max(probs)) if probs is not None else None,
            "probabilities": {
                models["classes"][int(class_id)]: float(probability)
                for class_id, probability in zip(model.classes_, probs)
            } if probs is not None else None,
        }
    return output


def cluster_label_map(models):
    train_clusters = models["kmeans"].predict(models["train_X"])
    return {
        int(cluster): int(np.bincount(models["train_y"][train_clusters == cluster]).argmax())
        for cluster in np.unique(train_clusters)
    }


def show_predictions(result, actual=None):
    st.subheader("Prediction Results")
    col1, col2 = st.columns(2)
    for col, name, title in ((col1, "logreg", "Logistic Regression"), (col2, "knn", "KNN")):
        with col:
            st.markdown(f"**{title}**")
            st.metric("Predicted class", result[name]["label"])
            if result[name]["confidence"] is not None:
                st.metric("Confidence", f'{result[name]["confidence"]:.2%}')
            if actual is not None:
                if result[name]["label"] == actual:
                    st.success("Correct prediction")
                else:
                    st.warning("Incorrect prediction")
    for name, title in (("logreg", "Logistic Regression"), ("knn", "KNN")):
        probabilities = result[name]["probabilities"]
        if probabilities:
            st.plotly_chart(
                px.bar(pd.DataFrame({"Class": list(probabilities), "Probability": list(probabilities.values())}),
                       x="Class", y="Probability", range_y=[0, 1], title=f"{title} probabilities"),
                use_container_width=True,
            )


def show_classifier_evaluation(models):
    st.subheader("Held-out test set")
    classes = models["classes"]
    y_test = models["test_y"]
    for name, title in (("logreg", "Logistic Regression"), ("knn", "KNN Classifier")):
        predictions = models[name].predict(models["test_X"])
        accuracy = accuracy_score(y_test, predictions)
        report = classification_report(
            y_test, predictions, labels=np.arange(len(classes)), target_names=classes,
            output_dict=True, zero_division=0,
        )
        with st.expander(f"{title} — accuracy {accuracy:.1%}", expanded=(name == "logreg")):
            st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)
            matrix = confusion_matrix(y_test, predictions, labels=np.arange(len(classes)))
            fig = px.imshow(matrix, x=classes, y=classes, text_auto=True, aspect="auto",
                            labels={"x": "Predicted", "y": "True", "color": "Images"},
                            title=f"{title} confusion matrix")
            st.plotly_chart(fig, use_container_width=True)


def show_clustering_evaluation(models):
    classes = models["classes"]
    y_test = models["test_y"]
    test_clusters = models["kmeans"].predict(models["test_X"])
    mapping = cluster_label_map(models)
    mapped_predictions = np.asarray([mapping[int(cluster)] for cluster in test_clusters])
    # Use the same feature space as the saved K-Means pipeline (L2 normalization).
    test_normalized = models["kmeans"][:-1].transform(models["test_X"])
    score = silhouette_score(test_normalized, test_clusters)
    st.metric("K-Means test silhouette score", f"{score:.4f}")
    st.metric("K-Means mapped test accuracy", f"{accuracy_score(y_test, mapped_predictions):.1%}")
    st.caption("Each cluster is assigned the most frequent true class among training images in that cluster.")
    rows = [{"Cluster": cluster, "Mapped class": classes[label]}
            for cluster, label in sorted(mapping.items())]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    with st.expander("K-Means per-class metrics and confusion matrix", expanded=True):
        report = classification_report(y_test, mapped_predictions, labels=np.arange(len(classes)),
                                       target_names=classes, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)
        matrix = confusion_matrix(y_test, mapped_predictions, labels=np.arange(len(classes)))
        fig = px.imshow(matrix, x=classes, y=classes, text_auto=True, aspect="auto",
                        labels={"x": "Predicted mapped class", "y": "True class", "color": "Images"},
                        title="K-Means mapped confusion matrix")
        st.plotly_chart(fig, use_container_width=True)
    st.info(
        "Logistic Regression and KNN are supervised classifiers: they learn from images paired "
        "with known labels. K-Means is unsupervised: it groups images by feature similarity "
        "without seeing labels; labels are used afterward only to name each cluster and calculate accuracy."
    )


def show_clustering(files, models):
    images = [Image.open(file).convert("RGB") for file in files]
    X = np.vstack([extract_features(image, models["preprocessor"])[0] for image in images])
    cluster_ids = models["kmeans"].predict(X)
    mapping = cluster_label_map(models)
    for cluster in sorted(set(cluster_ids)):
        st.markdown(f"**Cluster {cluster} · mapped to {models['classes'][mapping[int(cluster)]]}**")
        columns = st.columns(3)
        for index in np.where(cluster_ids == cluster)[0]:
            with columns[index % 3]:
                st.image(images[index], caption=files[index].name, use_container_width=True)
    counts = pd.Series(cluster_ids).value_counts().sort_index()
    chart_data = pd.DataFrame({"Cluster": counts.index.astype(str), "Images": counts.values})
    st.plotly_chart(px.bar(chart_data, x="Cluster", y="Images", text="Images",
                           title="Uploaded images per cluster"), use_container_width=True)
    if len(set(cluster_ids)) > 1 and len(set(cluster_ids)) < len(cluster_ids):
        normalized = models["kmeans"][:-1].transform(X)
        st.metric("Uploaded image silhouette score", f"{silhouette_score(normalized, cluster_ids):.4f}")


def render():
    st.title("Image Analysis")
    try:
        models = load_models()
    except Exception as error:
        st.error(f"Could not load image models: {error}")
        return

    st.caption("Five classes: forest, glacier, mountain, sea, and street.")
    with st.expander("Image preparation and features"):
        st.write("Every image is resized to 128 × 128 pixels and pixel values are normalized to [0, 1].")
        st.write("Features combine HOG edges and RGB color histograms, followed by scaling and PCA (415 features).")
    results = models["results"]
    knn_params = results.get("best_knn_params", {})
    st.caption(
        f"Validation tuning: Logistic Regression C={results.get('best_logistic_regression_C')} "
        f"(accuracy {results.get('best_logistic_regression_validation_accuracy', 0):.1%}); "
        f"KNN k={knn_params.get('n_neighbors')}, weights={knn_params.get('weights')}, "
        f"p={knn_params.get('p')} (accuracy {results.get('best_knn_validation_accuracy', 0):.1%})."
    )

    classification_tab, clustering_tab = st.tabs(["Image Classification", "K-Means Clustering"])
    with classification_tab:
        mode = st.radio("Choose input method", ["Demo Examples", "Manual Upload"],
                        horizontal=True, key="image_mode")
        image = None
        actual = None
        if mode == "Demo Examples":
            actual = st.selectbox("Choose image class", list(DEMO_IMAGES), key="demo_class")
            choices = DEMO_IMAGES[actual].copy()
            if actual == "glacier":
                choices.append("20087.jpg")
            filename = st.selectbox("Choose test image", choices, key=f"demo_image_{actual}")
            path = DEMO_DIR / actual / filename
            st.caption(f"Actual class: {actual}. Selected demo images are not an overall accuracy estimate.")
            if filename == "20087.jpg":
                st.caption("Challenge example: the recorded classifiers disagreed on this image.")
            if path.is_file():
                try:
                    image = Image.open(path).convert("RGB")
                except Exception as error:
                    st.error(f"Could not open demo image: {error}")
            else:
                st.warning(f"Missing demo image: {actual}/{filename}")
        else:
            uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"], key="classify")
            if uploaded is not None:
                try:
                    image = Image.open(uploaded).convert("RGB")
                except Exception as error:
                    st.error(f"Could not open image: {error}")
        if image is not None:
            st.image(image, width=300)
            if st.button("Classify image"):
                try:
                    show_predictions(predict_image(image, models), actual)
                except Exception as error:
                    st.error(f"Classification failed: {error}")
        st.divider()
        show_classifier_evaluation(models)
    with clustering_tab:
        show_clustering_evaluation(models)
        st.divider()
        mode = st.radio("Choose clustering input", ["Demo Dataset", "Manual Upload"],
                        horizontal=True, key="cluster_mode")
        files = []
        if mode == "Demo Dataset":
            groups = {
                "All five classes — 15 images": list(DEMO_IMAGES),
                "Forest and Sea — 6 images": ["forest", "sea"],
                "Glacier and Mountain — 6 images": ["glacier", "mountain"],
            }
            group = st.selectbox("Choose demo dataset", list(groups), key="cluster_group")
            files = [DEMO_DIR / label / name for label in groups[group] for name in DEMO_IMAGES[label]]
            missing = [f"{p.parent.name}/{p.name}" for p in files if not p.is_file()]
            if missing:
                st.warning("Missing demo images: " + ", ".join(missing))
                files = []
            else:
                st.caption(f"{len(files)} original test images selected. Cluster assignments are calculated live.")
        else:
            files = st.file_uploader("Try clustering your own images", type=["jpg", "jpeg", "png", "bmp"],
                                     accept_multiple_files=True, key="cluster")
        if files and st.button("Cluster images"):
            try:
                show_clustering(files, models)
            except Exception as error:
                st.error(f"Clustering failed: {error}")


if __name__ == "__main__":
    render()
