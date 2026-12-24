"""Présentation de l'atelier. Aucune donnée de session n'est envoyée à un service tiers."""
from base64 import b64encode
from html import escape
from math import sin, exp
import streamlit as st
from src.samples import apercu, image_to_png_bytes


def theme():
    st.html("""<style>
    .stMainBlockContainer, [data-testid=stMainBlockContainer]{max-width:1440px;padding:3.9rem 3.4% 3rem}
    [data-testid=stSidebar]{border-right:1px solid #dce4f0;min-width:310px}
    [data-testid=stSidebarUserContent]{padding:0 0.15rem 2rem}
    [data-testid=stSidebar] [data-testid=stVerticalBlock]{gap:.7rem}
    [data-testid=stSidebar] hr{margin:8px 0;border-color:#e3eaf4}
    [data-testid=stSidebar] input{font-variant-numeric:tabular-nums;font-size:14px}
    [data-testid=stSidebar] [data-baseweb=input],[data-testid=stSidebar] [data-baseweb=select]>div{background:#f5f8fc;border:1px solid #dfe6f1;border-radius:9px}
    [data-testid=stSidebar] [data-baseweb=input]:focus-within{border-color:#115bd9}
    [data-testid=stSidebar] [data-testid=stWidgetLabel] p{font-size:13px}
    .brand8{display:flex;align-items:center;gap:11px;font-size:23px;font-weight:750;letter-spacing:-1px;margin:0 0 10px}
    .brand8:before{content:"";width:31px;height:31px;transform:rotate(45deg) scale(.69);background:#193a76;box-shadow:5px 5px #18baa6,10px 10px #1a58cc;margin:-7px 5px 0 0}.brand8 svg{display:none}.brand8 span{font-weight:400;color:#486184}
    .label8{font-size:16px;font-weight:700;letter-spacing:-.3px;display:flex;align-items:center;gap:10px}
    .label8 b{color:#1259c9;background:#eaf2ff;padding:4px 7px;font:600 12px monospace;border-radius:6px}
    .hero8{background:linear-gradient(110deg,#091e42,#123873);position:relative;overflow:hidden;border-radius:20px;padding:26px 32px;color:white}
    .hero8 img{height:100%;width:53%;position:absolute;right:0;top:0;object-fit:cover;mask-image:linear-gradient(90deg,transparent,#000 40%)}
    .hero8 h1{margin:0!important;position:relative;color:white!important;letter-spacing:-1.3px;font-size:clamp(25px,2.6vw,40px);line-height:1.16;padding:7px 0}
    .hero8 small,.hero8 div{position:relative}
    .hero8 small{letter-spacing:2px;font:600 11px monospace;color:#71efdc}
    .hero8 div{font-size:14px;color:#d7e5ff}
    [data-baseweb=tab-list]{gap:clamp(14px,2vw,36px)}
    [data-baseweb=tab] p{font-size:14px;font-weight:600}
    [data-baseweb=tab-panel]{padding-top:18px}
    [data-testid=stMetric]{background:white;border:1px solid #dfe6ef;border-radius:14px;padding:13px 17px;min-height:92px}
    [data-testid=stMetricLabel] p{color:#536986;font-size:13px}
    [data-testid=stMetricValue]{font-size:clamp(18px,1.7vw,26px);font-weight:650;letter-spacing:-.6px}
    .pair8{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
    .panel8{padding:16px 18px 18px;border:1px solid #dfe6ef;border-radius:16px;background:white}
    .panel8 header{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:14px;font-weight:650;font-size:16px}
    .panel8 small{color:#1554b7;background:#edf4ff;font:600 11px monospace;padding:5px 9px;border-radius:6px}
    .panel8:last-child small{background:#def7f1;color:#126357}
    .frame8{background-color:#f0f4fa;background-image:radial-gradient(#d2ddea .85px,transparent .95px);background-size:12px 12px;border-radius:9px;display:grid;place-items:center;padding:12px}
    .frame8 img{height:clamp(185px,30vh,370px);width:100%;object-fit:contain;image-rendering:pixelated;border-radius:3px}
    .panel8 footer{font-size:13px;color:#4b607b;margin-top:11px;overflow-wrap:anywhere}
    [data-testid=stDownloadButton] button,[data-testid=stButton] button{border-radius:9px;font-weight:600}
    .stMain [data-testid=stDownloadButton] button{min-height:44px}
    .fiche8{display:flex;align-items:center;justify-content:space-between;gap:10px}
    .fiche8 b{font-size:20px;letter-spacing:-.4px}
    .fiche8 small{font:600 12px monospace;padding:5px 10px;border-radius:6px;color:#1554b7;background:#edf4ff}
    .fiche8 .Moderne{color:#126357;background:#def7f1}
    .fiche8 .Obsolète{color:#8a4b00;background:#fff1d6}
    .choix8{display:flex;flex-direction:column;gap:8px;min-height:130px}
    .choix8 b{font-size:22px;letter-spacing:-.5px}
    .choix8 p{margin:0;color:#4b607b;font-size:15px;line-height:1.5}
    .choix8 small{color:#1554b7;font:600 12px monospace;line-height:1.7}
    .stMain h3{letter-spacing:-.4px;font-size:20px}
    @media(max-width:950px){.pair8{grid-template-columns:1fr}.hero8{padding:20px}.hero8 img{opacity:.42}.hero8 div{font-size:13px}}
    @media(max-width:700px){.stMainBlockContainer{padding:4rem 14px 2rem}.stMain [data-testid=stHorizontalBlock]:has([data-testid=stMetric]){display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}[data-testid=stMetric]{padding:12px;min-height:80px}.hero8 h1{max-width:270px}}
    </style>""")


def titre_fiche(nom, statut):
    st.html(f'<div class="fiche8"><b>{escape(nom)}</b><small class="{escape(statut)}">{escape(statut)}</small></div>')


def header(titre, sous_titre):
    # Tracé décoratif indépendant des images et de la clé.
    curves = []
    for i in range(38):
        points = []
        for x in range(0, 621, 5):
            y = 108 + (i-19)*2.55 + 62*sin(x/78+i*.072)*exp(-((x-384)/235)**2)
            points.append(f"{x},{y:.1f}")
        curves.append(f'<polyline points="{" ".join(points)}" stroke="url(#a)" />')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 620 220" fill="none">'
           '<defs><linearGradient id="a"><stop stop-color="#2673ff"/><stop offset=".65" stop-color="#58f2dd"/><stop offset="1" stop-color="#73b6ff"/></linearGradient></defs>'
           + ''.join(curves) + '</svg>')
    st.html(f"""<section class="hero8"><img alt="" src="data:image/svg+xml;base64,{b64encode(svg.encode()).decode()}">
    <small>PROJET 08 &nbsp; / &nbsp; ENS DE MEKNÈS</small>
    <h1>{escape(titre)}</h1><div>{escape(sous_titre)}</div></section>""")


def brand(etape):
    """Logo, retour à l'accueil et titre de la première étape de la barre latérale."""
    st.html("""<div class="brand8"><svg width="40" height="40" viewBox="0 0 40 40">
    <path fill="#1a58cc" d="M1 27L20 17 39 27 20 37Z"/>
    <path fill="#18baa6" d="M1 20L20 10 39 20 20 30Z"/>
    <path fill="#193a76" d="M1 13L20 3 39 13 20 23Z"/></svg><div>Chaos<span>Crypt</span></div></div>""")
    st.page_link("vues/accueil.py", label="Changer d’espace", icon=":material/arrow_back:")
    etiquette("01", etape)


def etiquette(numero, titre):
    st.html(f'<div class="label8"><b>{numero}</b> {escape(titre)}</div>')


def pair(left, right, name, decrypt=False):
    def panel(img, title, badge, caption):
        src = b64encode(image_to_png_bytes(apercu(img))).decode()
        return f'<div class="panel8"><header>{title}<small>{badge}</small></header><div class="frame8"><img src="data:image/png;base64,{src}" alt="{title}"></div><footer>{escape(caption)}</footer></div>'
    a = panel(left, 'Image chiffrée' if decrypt else 'Image originale', 'ENTRÉE', name)
    b = panel(right, 'Image déchiffrée' if decrypt else 'Image chiffrée', 'SORTIE', 'Restitution RGB' if decrypt else 'PNG sans perte')
    st.html(f'<div class="pair8">{a}{b}</div>')
