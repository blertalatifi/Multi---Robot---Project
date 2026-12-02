MULTIROBOT — STREAMLIT DASHBOARD

INSTALLIMI
1. Ekstrakto ZIP-in. Kopjo app.py, simulation.py, requirements.txt dhe folderin .streamlit brenda MultiRobot_Final, pranë notebook-ut dhe modelit ekzistues.
2. Në terminalin e VS Code, në folderin MultiRobot_Final:
   python -m pip install -r requirements.txt
3. Nise dashboard-in:
   python -m streamlit run app.py
   Nëse nuk hapet browser-i, vizito adresën Local URL që shfaq terminali.
4. Për ta ndalur serverin, shtyp Ctrl+C në terminalin e Streamlit.

Skedarët e nevojshëm (mos i fshi ose zëvendëso origjinalet):
  MultiRobot_Project_Cell196.ipynb
  madqn_final_model.pth
  app.py
  simulation.py
  requirements.txt
  .streamlit/config.toml (opsionale)

FUNKSIONET
Live simulation: A* (CELL 188/190, destinacionet, jo marrje/dorëzim real) dhe MADQN (CELL 143/147, modeli i ruajtur, marrje/dorëzim real). Start/Pause, Next step, Reset. Pengesa interaktive vetëm në demonstrimin A*. 
Saved notebook results: shfaq rezultatet e ruajtura, pa ekzekutuar notebook-un. HTML interaktiv është opt-in; vetëm nëse i beson përmbajtjes. Widget-et e Jupyter kërkojnë kernel dhe nuk riprodhohen automatikisht.
Project notes: burimet, kufizimet dhe dallimet midis demonstrimeve.

VERIFIKIMI
Modeli i dorëzuar u ngarkua me weights_only=True dhe strict=True.
U testua A* pa pengesë dhe me pengesat (0,4), (1,0): 3/3 destinacione, 17 hapa, 0 konflikte të vërejtura në secilin provim.
MADQN: 2/3 dërgesa, 100 hapa, shpërblimi -300, 0 konflikte të vërejtura në këtë provë.
Kontrolli i sintaksës Python kaloi. Ndërfaqja Streamlit nuk është testuar në browser në mjedisin e krijimit (Streamlit nuk ishte i instaluar aty).
Nuk është kryer trajnim apo modifikim i modelit. Ankandi, hibridi, pengesa lëvizëse dhe widget-et e tjera mbeten në notebook/arkiv, jo në panelin live.
