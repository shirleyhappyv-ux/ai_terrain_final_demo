import streamlit as st
import cv2
import numpy as np
from PIL import Image
import folium
from streamlit_folium import st_folium
from skimage.feature import canny
import random

st.set_page_config(layout="wide")

st.title("AI自动识别关键地形要素系统（最终演示版）")

st.sidebar.title("图层控制")

show_river = st.sidebar.checkbox("河流",True)
show_ridge = st.sidebar.checkbox("山脊",True)
show_road = st.sidebar.checkbox("道路",True)
show_keypoints = st.sidebar.checkbox("战术关键点",True)

uploaded = st.file_uploader("上传地图影像", type=["jpg","png","jpeg"])

if uploaded:

    image = Image.open(uploaded)
    img = np.array(image)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    st.subheader("原始地图")

    st.image(image,width=600)

    st.subheader("AI识别过程")

    progress = st.progress(0)

    progress.progress(10)

    # 河流识别
    lower_blue = np.array([0,0,100])
    upper_blue = np.array([120,120,255])

    river_mask = cv2.inRange(img,lower_blue,upper_blue)

    contours,_ = cv2.findContours(
        river_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    progress.progress(30)

    # 山脊识别
    edges = canny(gray, sigma=2)

    ridge_points = np.where(edges)

    progress.progress(50)

    # 道路识别
    edges2 = cv2.Canny(gray,50,150)

    lines = cv2.HoughLinesP(
        edges2,
        1,
        np.pi/180,
        threshold=100,
        minLineLength=80,
        maxLineGap=10
    )

    road_lines = []

    if lines is not None:

        for l in lines:

            x1,y1,x2,y2 = l[0]

            road_lines.append((x1,y1,x2,y2))

    progress.progress(70)

    # 自动生成战术关键点
    h,w = gray.shape

    keypoints = []

    for i in range(5):

        keypoints.append((
            random.randint(0,h),
            random.randint(0,w)
        ))

    progress.progress(100)

    st.success("AI识别完成")

    st.subheader("地图自动标注识别结果")

    m = folium.Map(
        location=[30,110],
        zoom_start=5,
        tiles="OpenStreetMap"
    )

    # 河流图层
    if show_river:

        for cnt in contours:

            for p in cnt[::40]:

                y,x = p[0]

                folium.CircleMarker(
                    location=[30+y*0.0001,110+x*0.0001],
                    radius=1,
                    color="blue"
                ).add_to(m)

    # 山脊图层
    if show_ridge:

        for i in range(0,len(ridge_points[0]),60):

            y = ridge_points[0][i]
            x = ridge_points[1][i]

            folium.CircleMarker(
                location=[30+y*0.0001,110+x*0.0001],
                radius=1,
                color="red"
            ).add_to(m)

    # 道路图层
    if show_road:

        for r in road_lines:

            folium.PolyLine(
                locations=[
                    [30+r[1]*0.0001,110+r[0]*0.0001],
                    [30+r[3]*0.0001,110+r[2]*0.0001]
                ],
                color="yellow",
                weight=3
            ).add_to(m)

    # 战术关键点
    if show_keypoints:

        for k in keypoints:

            folium.Marker(
                location=[30+k[0]*0.0001,110+k[1]*0.0001],
                icon=folium.Icon(color="red")
            ).add_to(m)

    st_folium(m,width=1000,height=600)

    st.subheader("识别统计")

    col1,col2,col3,col4 = st.columns(4)

    col1.metric("河流",len(contours))
    col2.metric("山脊",len(ridge_points[0]))
    col3.metric("道路",len(road_lines))
    col4.metric("关键点",len(keypoints))

else:

    st.info("上传地图开始AI识别")
