from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent


st.set_page_config(
    page_title="MTB与NTM诊断预测",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_model():
    try:
        return joblib.load(BASE_DIR / "0.75-10_RF_model.pkl")
    except FileNotFoundError:
        st.error("未找到模型文件，请检查模型文件路径。")
        return None


@st.cache_data
def load_image():
    image_path = BASE_DIR / "img-zh.jpg"

    try:
        # 缓存前完整解码图片，避免重复使用延迟加载的PIL对象。
        with Image.open(image_path) as img:
            img.load()
            return np.array(img.convert("RGB"))
    except FileNotFoundError:
        st.warning("未找到图片文件，将不显示顶部图片。")
        return None
    except (OSError, ValueError) as e:
        st.warning(f"图片加载失败：{e}")
        return None


model = load_model()
image = load_image()


def predict_diagnosis(input_data):
    try:
        test = np.array([input_data])
        prediction = model.predict(test)
        probability = model.predict_proba(test)[0]

        diagnosis = "MTB" if prediction[0] == 0 else "NTM"
        confidence = max(probability) * 100

        return diagnosis, confidence
    except Exception as e:
        st.error(f"预测过程中发生错误：{e}")
        return None, None


def main():
    if image is not None:
        st.image(image, use_container_width=True)

    st.title("MTB与NTM诊断预测")
    st.markdown("请输入患者的临床指标，以预测结核分枝杆菌（MTB）或非结核分枝杆菌（NTM）。")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox(
            "性别",
            options=[0, 1],
            format_func=lambda x: "男" if x == 0 else "女",
        )
        alb = st.number_input(
            "白蛋白（ALB，35–50 g/L）",
            min_value=0.0,
            max_value=100.0,
            step=0.1,
        )
        cl = st.number_input(
            "血氯（Cl，98–106 mmol/L）",
            min_value=0.0,
            max_value=200.0,
            step=0.1,
        )
        cr = st.number_input(
            "肌酐（Cr，μmol/L）",
            min_value=0.0,
            max_value=200.0,
            step=0.1,
            help="男性：59–104 μmol/L；女性：45–84 μmol/L",
        )
        glb = st.number_input(
            "球蛋白（GLB，20–30 g/L）",
            min_value=0.0,
            max_value=100.0,
            step=0.1,
        )

    with col2:
        hdl = st.number_input(
            "高密度脂蛋白胆固醇（HDL-C，1.04–1.55 mmol/L）",
            min_value=0.0,
            max_value=5.0,
            step=0.01,
        )
        na = st.number_input(
            "血钠（Na，135–145 mmol/L）",
            min_value=0.0,
            max_value=200.0,
            step=0.1,
        )
        pa = st.number_input(
            "前白蛋白（PA，200–400 mg/L）",
            min_value=0.0,
            max_value=1000.0,
            step=1.0,
        )
        pct = st.number_input(
            "血小板压积（PCT，0.108–0.282%）",
            min_value=0.0,
            max_value=1.0,
            step=0.001,
        )
        tp = st.number_input(
            "总蛋白（TP，60–83 g/L）",
            min_value=0.0,
            max_value=150.0,
            step=0.1,
        )

    input_data = [gender, alb, cl, cr, glb, hdl, na, pa, pct, tp]

    if st.button("开始预测", key="predict_button"):
        if model is None:
            st.error("模型未成功加载，请检查模型文件。")
        elif any(value == 0 or value is None for value in input_data[1:]):
            st.warning("请完整填写所有临床指标后再进行预测。")
        else:
            diagnosis, confidence = predict_diagnosis(input_data)

            if diagnosis:
                st.markdown(
                    f"""
                    <div style="background-color: #f0f0f0; padding: 20px; border-radius: 10px; text-align: center;">
                        <h2 style="color: #C00000;">预测结果：{diagnosis}</h2>
                        <p style="font-size: 38px; color: #C00000; font-weight: bold;">
                            预测置信度：{confidence:.2f}%
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with st.sidebar:
        st.header("临床指标参考范围")
        st.markdown(
            """
            - 性别：男（0），女（1）
            - 白蛋白（ALB）：35–50 g/L
            - 血氯（Cl）：98–106 mmol/L
            - 肌酐（Cr）：
              - 男性：59–104 μmol/L
              - 女性：45–84 μmol/L
            - 球蛋白（GLB）：20–30 g/L
            - 高密度脂蛋白胆固醇（HDL-C）：1.04–1.55 mmol/L
            - 血钠（Na）：135–145 mmol/L
            - 前白蛋白（PA）：200–400 mg/L
            - 血小板压积（PCT）：0.108–0.282%
            - 总蛋白（TP）：60–83 g/L
            """
        )


if __name__ == "__main__":
    if model is not None:
        main()
    else:
        st.error("模型未成功加载，应用无法启动。")
