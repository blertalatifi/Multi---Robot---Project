from pathlib import Path
import json, re, base64
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
import simulation as sim
from simulation_v3 import HybridSimulation
import simulation_v4 as auction_lab
import simulation_v5 as moving_lab
import benchmark_v6 as benchmark
from dynamic_tasks import DynamicTaskSimulation
import scalability as scaling_lab
import madqn_optimization as learning_lab
import advanced_metrics as metrics_lab
from copy import deepcopy

HYBRID = "MADQN + A* recovery"

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='MultiRobot | Research Studio', page_icon='🤖', layout='wide')
st.markdown('''<style>
/* Presentation only: no simulation logic or stored research assets are changed. */
:root{--lab-ink:#17283d;--lab-muted:#52677d;--lab-line:#dbe5ef;--lab-accent:#245db6;--lab-surface:#fff;--lab-soft:#eef4fa}
.block-container{max-width:1480px;padding-top:2.7rem;padding-bottom:3rem}
[data-testid="stSidebar"]{border-right:1px solid var(--lab-line)}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding-top:.6rem}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"]{gap:3px}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:.45rem .6rem;border:1px solid transparent;border-radius:8px;transition:background-color .16s,border-color .16s;min-height:36px}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:rgba(52,120,246,.07)}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked){background:rgba(52,120,246,.10);border-color:rgba(52,120,246,.20)}
[data-testid="stMetric"]{height:100%;min-width:0;background:var(--lab-surface);border:1px solid var(--lab-line);border-radius:12px;padding:14px 16px;box-shadow:0 2px 8px rgba(23,40,61,.035)}
[data-testid="stMetricLabel"]{color:var(--lab-muted);font-weight:600}
[data-testid="stMetricValue"]{font-weight:650;letter-spacing:-.035em;color:var(--lab-ink);font-variant-numeric:tabular-nums}
[data-testid="stPlotlyChart"]{background:var(--lab-surface);border:1px solid var(--lab-line);border-radius:14px;padding:6px;overflow:hidden}
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stVerticalBlock"][style*="border"]{border-radius:12px}
.stButton button,.stDownloadButton button{border-radius:8px;min-height:42px;font-weight:600;transition:background-color .16s,border-color .16s}
.stButton button:focus-visible,.stDownloadButton button:focus-visible{outline:3px solid #80adf4;outline-offset:2px}
[data-testid="stAlert"]{border-radius:10px}
[data-testid="stDataFrame"]{border-radius:10px;overflow:hidden}
.lab-eyebrow{color:#42638a;font-size:.72rem;letter-spacing:.12em;font-weight:700;margin-bottom:.55rem}
.lab-header{padding:.35rem 0 .7rem;border-bottom:1px solid var(--lab-line);margin-bottom:.8rem}
.lab-header h1{font-size:clamp(1.85rem,3.2vw,2.55rem);letter-spacing:-.035em;margin:0;padding:0;line-height:1.15}
.lab-header p{color:var(--lab-muted);font-size:.95rem;margin:.55rem 0 .65rem;line-height:1.55}
.hero{padding:clamp(23px,3.5vw,42px);background:linear-gradient(112deg,#132d44 0%,#1a4964 100%);color:#f2f8ff;border:1px solid #244f6a;border-radius:16px;margin:0 0 .65rem;position:relative;overflow:hidden}
.hero::after{content:"";position:absolute;right:-22px;top:-48px;width:310px;height:310px;pointer-events:none;opacity:.16;background-image:linear-gradient(rgba(189,227,242,.45) 1px,transparent 1px),linear-gradient(90deg,rgba(189,227,242,.45) 1px,transparent 1px);background-size:29px 29px;transform:rotate(-10deg);mask-image:linear-gradient(135deg,transparent 8%,black 85%)}
.hero h1,.hero p,.hero .lab-eyebrow,.hero .hero-foot{position:relative;z-index:1}
.hero h1{color:#fff;font-size:clamp(2rem,3.6vw,3.15rem);line-height:1.12;letter-spacing:-.045em;margin:.45rem 0 .7rem;padding:0}
.hero p{color:#d2e4f2;max-width:700px;line-height:1.6;margin:0}
.hero .lab-eyebrow{color:#a9d9ed}
.hero-foot{margin-top:1.3rem;padding-top:.85rem;border-top:1px solid rgba(207,234,248,.24);color:#d4e9f4;font-size:.81rem;letter-spacing:.015em}
.module-index{font-size:.72rem;color:#466b8d;letter-spacing:.1em;font-weight:700;margin-bottom:.1rem}
.robot-name{display:flex;align-items:center;gap:8px;font-size:.94rem;font-weight:650}
.robot-dot{width:10px;height:10px;flex:0 0 10px;border-radius:50%;display:inline-block}
@media(max-width:720px){.block-container{padding-top:2rem}.hero{padding:22px}.hero::after{opacity:.07}[data-testid="stMetric"]{padding:10px 12px}}
@media(prefers-reduced-motion:reduce){.stButton button,.stDownloadButton button,[data-testid="stSidebar"] [data-testid="stRadio"] label{transition:none}}
</style>''', unsafe_allow_html=True)

def heading(kicker,title,subtitle):
    st.markdown(f'<div class="lab-header"><div class="lab-eyebrow">{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>',unsafe_allow_html=True)

COLORS = {'Robot 1':'#3478f6','Robot 2':'#ef9934','Robot 3':'#20a77c'}

@st.cache_resource
def model():
    return sim.load_saved_model()

@st.cache_data
def notebook():
    return json.loads((ROOT/'MultiRobot_Project_Cell196.ipynb').read_text(encoding='utf-8'))['cells']

def new_run(mode):
    if mode == 'A* visual demo':
        return sim.VisualSimulation()
    if mode == HYBRID:
        return HybridSimulation(model())
    return sim.MADQNSimulation(model())

def chart(run):
    fig = go.Figure(go.Heatmap(z=run.grid, x=list(range(10)),y=list(range(10)), zmin=0,zmax=1,
        colorscale=[[0,'#edf2f7'],[0.49,'#edf2f7'],[0.5,'#64748b'],[1,'#64748b']], showscale=False,
        xgap=2,ygap=2,hovertemplate='Row %{y}, column %{x}<extra></extra>'))
    for n,p in run.positions.items():
        color=COLORS[n]; route=run.routes.get(n)
        trace=[h[n] for h in run.history]
        fig.add_trace(go.Scatter(x=[p[1] for p in trace],y=[p[0] for p in trace],mode='lines',line=dict(color=color,width=3),opacity=.35,showlegend=False,hoverinfo='skip'))
        if route:
            fig.add_trace(go.Scatter(x=[p[1] for p in route],y=[p[0] for p in route],mode='lines',line=dict(color=color,dash='dot',width=2.5),showlegend=False,hoverinfo='skip'))
        g=sim.GOALS[n]; pickup=sim.task_assignments[n]['pickup']
        fig.add_trace(go.Scatter(x=[pickup[1]],y=[pickup[0]],mode='markers',marker=dict(symbol='square-open',size=14,color='#c18a13',line=dict(width=2)),showlegend=False,name=f'{n} pickup'))
        fig.add_trace(go.Scatter(x=[g[1]],y=[g[0]],mode='markers',marker=dict(symbol='star',size=21,color=color,line=dict(color='white',width=1)),showlegend=False,name=f'{n} goal'))
        fig.add_trace(go.Scatter(x=[p[1]],y=[p[0]],mode='markers+text',text=[n[-1]],textfont=dict(color='white',size=13),textposition='middle center',marker=dict(size=28,color=color,line=dict(color='white',width=2)),name=n))
    if run.dynamic:
        fig.add_trace(go.Scatter(x=[p[1] for p in run.dynamic],y=[p[0] for p in run.dynamic],mode='markers',marker=dict(symbol='x',color='#ef4444',size=19),name='Added obstacle'))
    fig.update_layout(height=600, margin=dict(l=44,r=20,t=20,b=70),legend=dict(orientation='h',y=-.11,x=.5,xanchor='center'),xaxis=dict(title='Column',tickmode='linear',tick0=0,dtick=1,range=[-.5,9.5],fixedrange=True,constrain='domain',showgrid=False,zeroline=False),yaxis=dict(title='Row',tickmode='linear',tick0=0,dtick=1,range=[9.5,-.5],scaleanchor='x',scaleratio=1,fixedrange=True,constrain='domain',showgrid=False,zeroline=False),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
    return fig

PAGES = ['Overview','Live simulation','Task auction','Moving obstacles','Dynamic tasks','Scalability testing','MADQN optimization','Performance comparison','Advanced metrics','Saved notebook results','Project notes']
st.sidebar.title('MultiRobot')
st.sidebar.caption('Warehouse Research Studio · V7')
page=st.sidebar.radio('Workspace',PAGES,key='workspace_v7')
st.sidebar.divider()
st.sidebar.caption('Autonomous systems · A* / MADQN / Hybrid / Auction')
st.sidebar.caption('Local research demonstrator • No model training')

# Leaving a simulation pauses its fragment, preserving the session state.
if page != 'Moving obstacles':
    st.session_state.moving_play=False
if page != 'Live simulation':
    st.session_state.running=False
if page != 'Dynamic tasks':
    st.session_state.dispatch_play=False

if page == 'Overview':
    st.markdown('''<div class="hero"><div class="lab-eyebrow">MULTIROBOT INTELLIGENCE / RESEARCH STUDIO</div><h1>Autonomous multi-robot<br>warehouse coordination</h1><p>Explore coordinated robot navigation, learned policies, task allocation and dynamic path replanning in a reproducible 10 × 10 warehouse. Run experiments and compare measured outcomes.</p><div class="hero-foot">Path planning &nbsp;·&nbsp; Reinforcement learning &nbsp;·&nbsp; Task allocation</div></div>''',unsafe_allow_html=True)
    a,b,c=st.columns(3)
    a.metric('Warehouse grid','10 × 10'); b.metric('Robots',3); c.metric('Benchmark algorithms',3)
    st.subheader('Research modules')
    modules=[('01','Live simulation','Inspect A* navigation, saved MADQN inference and hybrid recovery.','Live simulation'),('02','Task auction','Assign tasks by priority and cost; inspect a planned emergency route.','Task auction'),('03','Moving obstacles','Replay the two original dynamic-obstacle experiments.','Moving obstacles'),('04','Performance comparison','Run a matched benchmark and export measured results as CSV.','Performance comparison'),('05','Research archive','Browse saved plots, logs and opt-in HTML animations.','Saved notebook results'),('06','Project notes','Read methods, original notebook references and limitations.','Project notes'),('07','Dynamic tasks','Add new tasks during execution, allocate them by priority and replan around obstacles.','Dynamic tasks'),('08','Scalability testing','Measure online A* dispatch with larger teams and warehouse maps.','Scalability testing'),('09','MADQN optimization','Compare the original and separately fine-tuned learned policies.','MADQN optimization'),('10','Advanced metrics','Measure runtime, task efficiency and conflict diagnostics.','Advanced metrics')]
    def navigate(target):
        st.session_state.workspace_v7=target
    for i in range(0,len(modules),2):
        for col,(num,title,description,target) in zip(st.columns(2),modules[i:i+2]):
            with col:
                with st.container(border=True):
                    st.markdown(f'<div class="module-index">MODULE {num}</div>',unsafe_allow_html=True)
                    st.subheader(title)
                    st.write(description)
                    st.button('Open '+title.lower(),key='home_'+num,on_click=navigate,args=(target,),width='stretch')
    st.divider()
    st.subheader('Local research assets')
    for name,description in [('MultiRobot_Project_Cell196.ipynb','Original research notebook'),('madqn_final_model.pth','Saved model weights')]:
        if (ROOT/name).is_file(): st.success(f'{description}: available')
        else: st.warning(f'{description}: missing — place {name} beside app_v7.py.')
    st.caption('File availability is not a model integrity test. Benchmark results are calculated when you run the benchmark; no scores are fabricated or pre-filled.')

elif page == 'Live simulation':
    heading('01 / LIVE SIMULATION','MultiRobot Intelligence','Autonomous warehouse · interactive research demonstrator')
    mode=st.sidebar.radio('Algorithm',['A* visual demo','MADQN saved policy',HYBRID])
    if st.session_state.get('mode') != mode or 'run' not in st.session_state:
        try:
            st.session_state.run = new_run(mode)
        except Exception as e:
            st.error(f'Model/environment could not be loaded: {e}'); st.stop()
        st.session_state.mode=mode; st.session_state.running=False
    if mode=='A* visual demo':
        st.info('Original CELL 188/190 navigation demo. Stars are destinations; squares are pickup points for reference. Reaching a star here is not a verified pickup-and-delivery task.')
    elif mode == HYBRID:
        st.info('CELL 147 → 149C → 149D: run the saved MADQN policy first, then recover Robot 2 with A* if it is carrying an undelivered package. No retraining. Other robots wait during recovery.')
    else:
        st.info('Saved MADQN weights + recovered original training environment. No A* fallback, no retraining. Incomplete deliveries are displayed as such.')
    speed=st.sidebar.select_slider('Simulation speed',options=['Slow','Normal','Fast'],value='Normal',key='simulation_speed')
    interval={'Slow':1.0,'Normal':0.5,'Fast':0.2}[speed]
    st.sidebar.caption('Speed changes playback only, not the algorithms.')
    @st.fragment(run_every=interval if st.session_state.running else None)
    def live():
        run=st.session_state.run
        if st.session_state.running and not run.done:
            run.step()
        if run.done and st.session_state.running:
            st.session_state.running=False
            st.rerun()
        a,b,c,d=st.columns(4)
        a.metric('Robots',len(run.positions)); b.metric('Goals reached' if mode=='A* visual demo' else 'Deliveries',f'{sum(run.completed.values())}/{len(run.positions)}'); c.metric('Steps',run.steps); d.metric('Observed conflicts',run.collisions)
        st.progress(sum(run.completed.values())/len(run.positions),text=f'{sum(run.completed.values())} of {len(run.positions)} '+('destinations reached' if mode=='A* visual demo' else 'deliveries completed'))
        if mode == HYBRID:
            st.caption(f'Phase: {run.phase} · MADQN steps: {run.policy_steps} · A* recovery steps: {run.recovery_steps}')
            if run.policy_deliveries is not None:
                st.caption(f'Deliveries before recovery: {run.policy_deliveries}/3 · MADQN reward: {run.policy_reward:.1f} · A* recovery reward: {run.recovery_reward:.1f} · Action agreements: {run.agreements}/{run.recovery_steps}')
        main,side=st.columns([1.85,1],gap='large')
        with main:
            st.subheader('Warehouse map')
            st.plotly_chart(chart(run),width='stretch',config={'displayModeBar':False,'scrollZoom':False})
            st.caption('Solid faint lines: executed movement · dotted lines: current A* routes · stars: goals · squares: pickup points.')
        with side:
            st.subheader('Simulation controls')
            x,y=st.columns(2)
            if x.button('▶ Start',disabled=st.session_state.running or run.done,width='stretch',type='primary'):
                st.session_state.running=True; st.rerun()
            if y.button('⏸ Pause',disabled=not st.session_state.running,width='stretch'):
                st.session_state.running=False; st.rerun()
            x,y=st.columns(2)
            if x.button('Next step',disabled=st.session_state.running or run.done,width='stretch'):
                run.step(); st.rerun()
            if y.button('Reset',width='stretch'):
                st.session_state.run=new_run(mode);st.session_state.running=False;st.rerun()
            if mode=='A* visual demo':
                st.subheader('Dynamic obstacles')
                r,c=st.columns(2)
                row=r.number_input('Row',min_value=0,max_value=9,value=0,step=1)
                col=c.number_input('Column',min_value=0,max_value=9,value=4,step=1)
                if st.button('Add & replan',disabled=st.session_state.running,width='stretch'):
                    run.add_obstacle((int(row),int(col)));st.rerun()
            else:
                st.metric('Cumulative reward',f'{run.reward:.1f}')
                if mode == HYBRID:
                    st.metric('A* recovery steps',run.recovery_steps)
                    st.caption('Combined reward includes both phases; it is not the original MADQN-only reward.')
            st.subheader('Robot status')
            for n,p in run.positions.items():
                status='Reached goal' if run.completed[n] else 'Navigating'
                if mode!='A* visual demo':
                    status='Delivered' if run.completed[n] else 'Carrying' if run.carrying[n] else 'Pickup pending'
                with st.container(border=True):
                    left,right=st.columns([1,1])
                    left.markdown(f'<div class="robot-name"><span class="robot-dot" style="background:{COLORS[n]}"></span>{n}</div>',unsafe_allow_html=True)
                    right.caption(f'Row {p[0]} · Col {p[1]}')
                    st.caption(('✓ ' if run.completed[n] else '· ')+status)
            st.text(run.message)
            if run.done:
                if all(run.completed.values()): st.success('All destinations reached.' if mode=='A* visual demo' else 'All deliveries completed.')
                else: st.warning('Run ended with incomplete goals or deliveries.')
                st.caption('Reset to start again.')
    live()

elif page == 'Task auction':
    st.session_state.running=False
    heading('02 / TASK ALLOCATION','Task auction','Priority-based allocation · bidding and emergency route planning')
    scenario=st.radio('Experiment',['Standard auction (CELL 106)','Urgent task (CELL 137)','Safe emergency route (CELL 140)'],horizontal=True)
    busy=[]; route=None
    if scenario.startswith('Standard'):
        positions=auction_lab.STANDARD_POSITIONS
        tasks=deepcopy(auction_lab.STANDARD_TASKS)
        st.info('Highest priority first. The lowest Manhattan distance to pickup wins. Each robot receives at most one task.')
        for task,col in zip(tasks,st.columns(3)):
            task['priority']=col.number_input(f"{task['id']} priority",1,5,task['priority'],step=1,key='priority_'+task['id'])
        rounds,assignments=auction_lab.auction(positions,tasks)
        metric='Manhattan distance'
    elif scenario.startswith('Urgent'):
        positions=auction_lab.EMERGENCY_POSITIONS
        tasks=[deepcopy(auction_lab.EMERGENCY_TASK)]
        st.info('Original CELL 137 logical snapshot. Busy robots cannot bid. This example is not a warehouse route.')
        busy=st.multiselect('Busy robots',list(positions),default=['Robot 2'],key='auction_busy')
        rounds,assignments=auction_lab.auction(positions,tasks,busy)
        metric='Manhattan distance'
    else:
        positions=auction_lab.FINISHED_POSITIONS
        tasks=[deepcopy(auction_lab.EMERGENCY_TASK)]
        st.info('CELL 140 post-delivery positions. Other robots stay still. Only candidates with a verified pickup-and-delivery A* route can bid.')
        result,candidates=auction_lab.safe_emergency(positions,tasks[0],sim.warehouse)
        rounds=[result]; assignments={result['winner']:tasks[0]} if result['winner'] else {}
        route=candidates[result['winner']]['route'] if result['winner'] else None
        metric='A* pickup steps'
    a,b,c,d=st.columns(4)
    a.metric('Tasks assigned',f'{len(assignments)}/{len(tasks)}')
    b.metric('Initially free robots',len(positions)-len(busy))
    c.metric('Bids submitted',sum(len(r['bids']) for r in rounds))
    d.metric('Winning bid total',sum(r['bids'][r['winner']] for r in rounds if r['winner']))
    st.progress(len(assignments)/len(tasks),text=f'{len(assignments)} of {len(tasks)} tasks assigned (not delivered)')
    st.subheader('Auction rounds')
    table=[]
    for i,r in enumerate(rounds,1):
        t=r['task'];table.append({'Round':i,'Task':t['id'],'Priority':t['priority'],**{n:str(r['bids'][n]) if n in r['bids'] else '—' for n in positions},'Winner':r['winner'] or 'Unassigned'})
    st.table(table)
    st.caption(f'Bid metric: {metric}. A dash means unavailable or no safe route. Equal bids use robot name; equal priorities retain input order.')
    ix=st.slider('Inspect bidding round',1,len(rounds),1,key='auction_round')-1 if len(rounds)>1 else 0
    r=rounds[ix];task=r['task']
    left,right=st.columns([1.65,1],gap='large')
    with left:
        st.subheader('Allocation map')
        grid=sim.np.zeros((10,10),dtype=int) if scenario.startswith('Urgent') else sim.warehouse
        fig=go.Figure(go.Heatmap(z=grid,zmin=0,zmax=1,colorscale=[[0,'#edf2f7'],[.49,'#edf2f7'],[.5,'#64748b'],[1,'#64748b']],showscale=False,xgap=2,ygap=2,hoverinfo='skip'))
        if route:
            frame=st.slider('Route preview step',0,len(route)-1,0,key='auction_route_step')
            fig.add_trace(go.Scatter(x=[p[1] for p in route],y=[p[0] for p in route],mode='lines',line=dict(color='#20a77c',dash='dot',width=3),name='Verified A* plan'))
            fig.add_trace(go.Scatter(x=[p[1] for p in route[:frame+1]],y=[p[0] for p in route[:frame+1]],mode='lines',line=dict(color='#20a77c',width=4),name='Preview'))
        for n,pos in positions.items():
            p=route[frame] if route and n==r['winner'] else pos
            color='#94a3b8' if n not in r['bids'] else COLORS[n]
            fig.add_trace(go.Scatter(x=[p[1]],y=[p[0]],mode='markers+text',text=[n[-1]],textposition='middle center',textfont=dict(color='white',size=13),marker=dict(size=29,color=color,line=dict(color='white',width=2)),name=n))
        for k,sym,c in [('pickup','square-open','#c18a13'),('delivery','star','#137b59')]:
            p=task[k];fig.add_trace(go.Scatter(x=[p[1]],y=[p[0]],mode='markers',marker=dict(symbol=sym,size=22,color=c,line=dict(width=2)),name=k.title()))
        fig.update_layout(height=590,margin=dict(l=40,r=15,t=15,b=65),xaxis=dict(title='Column',range=[-.5,9.5],dtick=1,fixedrange=True,constrain='domain'),yaxis=dict(title='Row',range=[9.5,-.5],dtick=1,scaleanchor='x',scaleratio=1,fixedrange=True,constrain='domain'),legend=dict(orientation='h',y=-.14),paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig,width='stretch',config={'displayModeBar':False})
    with right:
        st.subheader(f"Round {ix+1} · {task['id']}")
        st.caption(f"Priority {task['priority']} · Pickup {task['pickup']} · Delivery {task['delivery']}")
        for n in positions:
            if n in r['bids']: st.metric(n,r['bids'][n],help=metric)
            else: st.caption(f'{n} · Unavailable for this round')
        if r['winner']: st.success(f"Winner: {r['winner']}")
        else: st.warning('No eligible robot. Task remains unassigned.')
        if route:
            st.metric('Planned route length',len(route)-1)
            st.success('Route safety checks passed against static obstacles and stationary robots.')
            st.caption('The slider previews the verified plan, not an executed delivery.')
    st.subheader('Final assignments')
    for n in positions:
        t=assignments.get(n)
        st.write(f"**{n}** — {t['id']} (priority {t['priority']})" if t else f"**{n}** — {'Busy' if n in busy else 'Unassigned'}")
    st.caption('Recomputes the auction locally without altering the saved model, notebook, or live simulation. Assignments are not completed deliveries.')

elif page == 'Moving obstacles':
    st.session_state.running=False
    heading('03 / DYNAMIC ENVIRONMENT','Moving obstacles','Coordinated deliveries and live A* replanning')
    experiment=st.radio('Experiment',['Coordinated warehouse (CELL 131)','Robot 2 replanning (CELL 152)'],horizontal=True,key='moving_experiment')
    coordinated=experiment.startswith('Coordinated')
    factory=moving_lab.MovingWarehouse if coordinated else moving_lab.MovingRecovery
    if st.session_state.get('moving_mode')!=experiment or 'moving_run' not in st.session_state:
        st.session_state.moving_mode=experiment
        st.session_state.moving_run=factory()
        st.session_state.moving_play=False
    if coordinated:
        st.info('CELL 131: three robots execute pickup and delivery with coordinated space-time A*. Obstacle proposals occur before moves at schedule steps 3, 6, 9 and 12. Occupied, protected or static cells are rejected.')
    else:
        st.info('CELL 152: Robot 2 replans at every step from (8, 9) to (8, 5); Robots 1 and 3 remain stationary. This is a navigation test, not a fresh pickup-and-delivery episode. The original sampled obstacle schedule includes a static shelf cell.')
    speed=st.sidebar.select_slider('Playback speed',['Slow','Normal','Fast'],value='Normal',key='moving_speed')
    interval={'Slow':1.0,'Normal':0.5,'Fast':0.2}[speed]
    @st.fragment(run_every=interval if st.session_state.moving_play else None)
    def moving_live():
        run=st.session_state.moving_run
        if st.session_state.moving_play and not run.done: run.step()
        if run.done and st.session_state.moving_play:
            st.session_state.moving_play=False; st.rerun()
        a,b,c,d=st.columns(4)
        a.metric('Deliveries' if coordinated else 'Goal reached',f'{sum(run.completed.values())}/3' if coordinated else ('Yes' if run.reached else 'No'))
        b.metric('Steps',run.steps);c.metric('Planning rounds',run.replans);d.metric('Observed conflicts',run.collisions)
        st.progress(sum(run.completed.values())/3 if coordinated else float(run.reached),text=f'{sum(run.completed.values())} of 3 deliveries completed' if coordinated else ('Destination reached' if run.reached else 'Navigating to destination'))
        left,right=st.columns([1.8,1],gap='large')
        with left:
            st.subheader('Warehouse map')
            # Keep static shelves visible independently of the active obstacle.
            fig=go.Figure(go.Heatmap(z=sim.warehouse,zmin=0,zmax=1,colorscale=[[0,'#edf2f7'],[.49,'#edf2f7'],[.5,'#64748b'],[1,'#64748b']],showscale=False,xgap=2,ygap=2,hovertemplate='Row %{y}, col %{x}<extra></extra>'))
            for n,p in run.positions.items():
                color=COLORS[n]; trace=[h[n] for h in run.history]; route=run.routes.get(n)
                fig.add_trace(go.Scatter(x=[q[1] for q in trace],y=[q[0] for q in trace],mode='lines',line=dict(color=color,width=3),opacity=.5,showlegend=False))
                if route: fig.add_trace(go.Scatter(x=[q[1] for q in route],y=[q[0] for q in route],mode='lines',line=dict(color=color,width=2.5,dash='dot'),showlegend=False))
                if coordinated:
                    q=run.env.env.assignments[n]['pickup'];fig.add_trace(go.Scatter(x=[q[1]],y=[q[0]],mode='markers',marker=dict(symbol='square-open',size=15,color='#c18a13'),showlegend=False))
                    q=run.env.env.assignments[n]['delivery']
                else: q=run.goal if n=='Robot 2' else None
                if q is not None: fig.add_trace(go.Scatter(x=[q[1]],y=[q[0]],mode='markers',marker=dict(symbol='star',size=20,color=color),showlegend=False))
                fig.add_trace(go.Scatter(x=[p[1]],y=[p[0]],mode='markers+text',text=[n[-1]],textposition='middle center',textfont=dict(color='white',size=13),marker=dict(size=29,color=color,line=dict(color='white',width=2)),name=n))
            if run.obstacle is not None:
                p=run.obstacle;fig.add_trace(go.Scatter(x=[p[1]],y=[p[0]],mode='markers',marker=dict(symbol='x',size=23,color='#ef4444',line=dict(width=1,color='white')),name='Active obstacle'))
            fig.update_layout(height=600,margin=dict(l=40,r=15,t=15,b=70),xaxis=dict(title='Column',range=[-.5,9.5],dtick=1,fixedrange=True,constrain='domain'),yaxis=dict(title='Row',range=[9.5,-.5],dtick=1,scaleanchor='x',scaleratio=1,fixedrange=True,constrain='domain'),legend=dict(orientation='h',y=-.14),paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig,width='stretch',config={'displayModeBar':False})
            st.caption('Red X: active blocked cell · solid lines: executed paths · dotted lines: remaining plans · stars: destinations.')
        with right:
            st.subheader('Simulation controls')
            x,y=st.columns(2)
            if x.button('▶ Start',disabled=st.session_state.moving_play or run.done,key='moving_start',type='primary',width='stretch'):
                st.session_state.moving_play=True;st.rerun()
            if y.button('⏸ Pause',disabled=not st.session_state.moving_play,key='moving_pause',width='stretch'):
                st.session_state.moving_play=False;st.rerun()
            x,y=st.columns(2)
            if x.button('Next step',disabled=st.session_state.moving_play or run.done,key='moving_next',width='stretch'):
                run.step();st.rerun()
            if y.button('Reset',key='moving_reset',width='stretch'):
                st.session_state.moving_run=factory();st.session_state.moving_play=False;st.rerun()
            if coordinated:
                a,b=st.columns(2);a.metric('Accepted moves',run.accepted);b.metric('Rejected moves',run.rejected)
                a,b=st.columns(2);a.metric('Position collisions',run.position_collisions);b.metric('Swap collisions',run.swap_collisions)
                st.caption('Obstacle schedule (zero-based): '+', '.join(f'{k}: {v}' for k,v in moving_lab.SCHEDULE.items()))
            else:
                st.metric('Path changes',run.path_changes);st.metric('Waiting steps',run.waits)
                st.caption('Path changes count divergence from the previous planned next cell, not every planning call.')
            st.subheader('Robot status')
            for n,p in run.positions.items():
                status=('Delivered' if run.completed[n] else 'Carrying' if run.carrying[n] else 'Pickup pending') if coordinated else ('Stationary' if n!='Robot 2' else 'Reached goal' if run.reached else 'Navigating')
                with st.container(border=True): st.write(f'**{n}** · {p} · {status}')
            st.caption(run.message)
            if run.done:
                if (all(run.completed.values()) if coordinated else run.reached) and run.collisions==0: st.success('Experiment completed with no observed conflicts.')
                else: st.warning('Experiment ended; inspect results.')
        st.subheader('Obstacle events')
        if run.events: st.table(run.events)
        else: st.caption('No obstacle events yet. Start the simulation or use Next step.')
        st.caption('Original fixed scenarios; no training, no modification of saved weights. Results do not establish safety in arbitrary or continuous physical environments.')
    moving_live()

elif page == 'Dynamic tasks':
    heading('07 / ONLINE DISPATCH','Dynamic task execution','Live priority auction, pickup and delivery, and dynamic obstacle replanning')
    st.info('New integrated A* experiment: tasks can arrive while robots are busy. Free robots bid using A* pickup distance; queued jobs are processed by priority. In-progress deliveries are not interrupted. This is a separate planner, not MADQN inference.')
    a,b=st.columns(2)
    auto=a.checkbox('Automatic emergency task at step 3',value=True,key='dispatch_auto')
    obs=b.checkbox('Automatic obstacle changes at steps 4 and 8',value=True,key='dispatch_obs')
    st.caption('Change these settings and click Reset to start a new experiment. Pause to add a custom task or move an obstacle without resetting the current run.')
    if 'dispatch_run' not in st.session_state:
        st.session_state.dispatch_run=DynamicTaskSimulation(auto,obs)
        st.session_state.dispatch_play=False
    speed=st.sidebar.select_slider('Dispatch playback speed',['Slow','Normal','Fast'],value='Normal',key='dispatch_speed')
    interval={'Slow':1.0,'Normal':0.5,'Fast':0.2}[speed]
    @st.fragment(run_every=interval if st.session_state.get('dispatch_play',False) else None)
    def dispatch_live():
        run=st.session_state.dispatch_run
        if st.session_state.dispatch_play and not run.done: run.step()
        if run.done and st.session_state.dispatch_play:
            st.session_state.dispatch_play=False;st.rerun()
        a,b,c,d=st.columns(4)
        a.metric('Deliveries',f'{run.delivered}/{len(run.jobs)}');b.metric('Queued tasks',run.pending)
        c.metric('Steps',run.steps);d.metric('Safety stops',run.conflicts)
        st.progress(run.delivered/len(run.jobs),text=f'{run.delivered} of {len(run.jobs)} arrived tasks delivered')
        left,right=st.columns([1.65,1],gap='large')
        with left:
            st.subheader('Warehouse map')
            fig=go.Figure(go.Heatmap(z=sim.warehouse,zmin=0,zmax=1,colorscale=[[0,'#edf2f7'],[.49,'#edf2f7'],[.5,'#64748b'],[1,'#64748b']],showscale=False,xgap=2,ygap=2,hovertemplate='Row %{y}, col %{x}<extra></extra>'))
            for n,p in run.positions.items():
                color=COLORS[n];trace=[h[n] for h in run.history];route=run.routes.get(n)
                fig.add_trace(go.Scatter(x=[q[1] for q in trace],y=[q[0] for q in trace],mode='lines',line=dict(color=color,width=3),opacity=.4,showlegend=False))
                if route:
                    plan=[p]+route if route[0]!=p else route
                    fig.add_trace(go.Scatter(x=[q[1] for q in plan],y=[q[0] for q in plan],mode='lines',line=dict(color=color,dash='dot',width=2),showlegend=False))
            for job in run.jobs:
                if job['status']=='Delivered':continue
                color=COLORS.get(job['robot'],'#7c3aed')
                for kind,symbol in [('pickup','square-open'),('delivery','star')]:
                    if kind=='pickup' and job['status']=='Carrying':continue
                    q=job[kind]
                    fig.add_trace(go.Scatter(x=[q[1]],y=[q[0]],mode='markers',marker=dict(symbol=symbol,size=16,color=color),name=f"{job['id']} {kind}",showlegend=False))
            if run.obstacle is not None:
                p=run.obstacle;fig.add_trace(go.Scatter(x=[p[1]],y=[p[0]],mode='markers',marker=dict(symbol='x',size=22,color='#ef4444'),name='Active obstacle'))
            for n,p in run.positions.items():
                fig.add_trace(go.Scatter(x=[p[1]],y=[p[0]],mode='markers+text',text=[n[-1]],textposition='middle center',textfont=dict(color='white',size=13),marker=dict(size=29,color=COLORS[n],line=dict(color='white',width=2)),name=n))
            fig.update_layout(height=590,margin=dict(l=40,r=15,t=15,b=70),xaxis=dict(title='Column',range=[-.5,9.5],dtick=1,fixedrange=True,constrain='domain'),yaxis=dict(title='Row',range=[9.5,-.5],dtick=1,scaleanchor='x',scaleratio=1,fixedrange=True,constrain='domain'),legend=dict(orientation='h',y=-.14),paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig,width='stretch',config={'displayModeBar':False})
            st.caption('Squares: pickup · stars: delivery · purple: queued task · red X: active obstacle. Solid lines show executed moves; dotted lines are the latest tentative routes, replanned next tick.')
        with right:
            st.subheader('Simulation controls')
            x,y=st.columns(2)
            if x.button('▶ Start',key='dispatch_start',type='primary',disabled=st.session_state.dispatch_play or run.done,width='stretch'):
                st.session_state.dispatch_play=True;st.rerun()
            if y.button('⏸ Pause',key='dispatch_pause',disabled=not st.session_state.dispatch_play,width='stretch'):
                st.session_state.dispatch_play=False;st.rerun()
            x,y=st.columns(2)
            if x.button('Next step',key='dispatch_next',disabled=st.session_state.dispatch_play or run.done,width='stretch'):
                run.step();st.rerun()
            if y.button('Reset',key='dispatch_reset',width='stretch'):
                st.session_state.dispatch_run=DynamicTaskSimulation(auto,obs);st.session_state.dispatch_play=False;st.rerun()
            st.caption(f'Step budget: {run.max_steps} · A* movement plans: {run.planning_calls} · Total moves: {run.moves} · Active robot waits: {run.waits}')
            st.subheader('Robot status')
            for n,p in run.positions.items():
                j=run.active[n]
                st.write(f"**{n}** · {p} · {j['id']} / {j['status']}" if j else f'**{n}** · {p} · Available')
            if run.done:
                if run.delivered==len(run.jobs) and not run.conflicts: st.success('All arrived tasks delivered.')
                else: st.warning('Run stopped with unfinished tasks or a safety stop.')
            disabled=st.session_state.dispatch_play or run.steps>=run.max_steps or bool(run.conflicts)
            st.subheader('Add a task')
            with st.form('dispatch_task'):
                x,y=st.columns(2)
                pr=x.number_input('Pickup row',0,9,7,step=1);pc=y.number_input('Pickup column',0,9,3,step=1)
                x,y=st.columns(2)
                dr=x.number_input('Delivery row',0,9,9,step=1);dc=y.number_input('Delivery column',0,9,9,step=1)
                priority=st.slider('Priority (5 = urgent)',1,5,5)
                if st.form_submit_button('Add to live queue',disabled=disabled,width='stretch'):
                    try:
                        run.add_task((int(pr),int(pc)),(int(dr),int(dc)),int(priority));st.rerun()
                    except ValueError as exc: st.error(str(exc))
            with st.form('dispatch_obstacle'):
                st.subheader('Move obstacle')
                x,y=st.columns(2)
                rr=x.number_input('Obstacle row',0,9,4,step=1);cc=y.number_input('Obstacle column',0,9,4,step=1)
                if st.form_submit_button('Move & replan next step',disabled=disabled,width='stretch'):
                    try:
                        run.move_obstacle((int(rr),int(cc)));st.rerun()
                    except ValueError as exc:st.error(str(exc))
        st.subheader('Task lifecycle')
        st.dataframe([{**j,'pickup':str(j['pickup']),'delivery':str(j['delivery'])} for j in run.jobs],hide_index=True)
        st.subheader('Event log')
        st.dataframe(run.events,hide_index=True)
        st.caption('Assignment occurs at a tick boundary. Busy robots finish their current jobs; priority resolves competition for free robots and next cells. Conservative cell reservations may cause waiting or deadlocks in other layouts. Safety stops count rejected invalid joint transitions, not all avoided conflicts. This is a discrete simulation, not a physical safety guarantee.')
    dispatch_live()

elif page == 'Scalability testing':
    heading('08 / SCALABILITY LAB','Scalability testing','Online A* dispatch · fixed workloads · larger robot teams')
    st.info('This experiment reuses the priority auction and conservative A* movement rules from Dynamic tasks. It does not evaluate the MADQN model at larger team sizes.')
    st.caption('For each warehouse size and seed, all team sizes share the same 12 tasks, task release times (0, 3, 8), obstacle proposals (4, 8), and starting-position prefix. Larger maps repeat the original shelf layout. Invalid obstacle proposals are rejected; their acceptance may differ by team.')
    sizes=st.multiselect('Warehouse dimensions',list(scaling_lab.MAP_SIZES),default=list(scaling_lab.MAP_SIZES),format_func=lambda x:f'{x} × {x}')
    if st.button('Run scalability benchmark',type='primary',disabled=not sizes):
        try:
            with st.spinner('Running fresh scaling experiments…'):
                st.session_state.scaling_rows=scaling_lab.run_benchmark(tuple(sorted(sizes)))
        except Exception as exc:
            st.session_state.pop('scaling_rows',None)
            st.error(f'Scalability benchmark failed: {exc}')
    rows=st.session_state.get('scaling_rows')
    if not rows:
        st.caption('Choose map sizes and run the benchmark. Three fixed seeds are used per team size and map; each run has a 200-step ceiling.')
    else:
        summary=scaling_lab.summarize(rows)
        a,b,c,d=st.columns(4)
        a.metric('Executed runs',len(rows))
        b.metric('Full deliveries',f"{sum(r['Deliveries']==r['Tasks'] for r in rows)}/{len(rows)} runs")
        c.metric('Observed conflicts',sum(r['Observed conflicts'] for r in rows))
        d.metric('Safety stops',sum(r['Safety stops'] for r in rows))
        st.caption('Results below reflect the last completed benchmark. Compute time is measured locally and varies by machine.')
        st.subheader('Mean results by warehouse and team size')
        st.dataframe(summary,hide_index=True)
        def scaling_plot(key,title):
            fig=go.Figure()
            colors=['#3478f6','#ef9934','#20a77c']
            for i,grid in enumerate(dict.fromkeys(r['Grid'] for r in summary)):
                group=[r for r in summary if r['Grid']==grid]
                fig.add_trace(go.Scatter(x=[r['Robots'] for r in group],y=[r[key] for r in group],name=grid,mode='lines+markers',line=dict(color=colors[i],width=3),marker=dict(size=9)))
            fig.update_layout(title=title,height=330,margin=dict(l=42,r=20,t=60,b=50),xaxis=dict(title='Robots',tickvals=list(scaling_lab.TEAM_SIZES)),yaxis=dict(rangemode='tozero'),legend=dict(orientation='h',y=-.25),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
            return fig
        a,b=st.columns(2)
        a.plotly_chart(scaling_plot('Steps','Mean simulation steps'),width='stretch')
        b.plotly_chart(scaling_plot('Success (%)','Mean delivery success (%)'),width='stretch')
        a,b=st.columns(2)
        a.plotly_chart(scaling_plot('Deliveries per 100 steps','Mean throughput'),width='stretch')
        b.plotly_chart(scaling_plot('Active waits','Mean active robot waits'),width='stretch')
        st.subheader('Individual runs')
        st.dataframe(rows,hide_index=True)
        st.download_button('Download scalability results (CSV)',scaling_lab.csv_results(rows).encode('utf-8-sig'),file_name='multirobot_scalability.csv',mime='text/csv')
        st.caption('Mean delivery steps per run = completion step minus arrival step, for completed tasks only. Active waits count active robots unable to advance in a tick. Observed conflicts are executed same-cell and swap events; safety stops are rejected invalid joint transitions. Throughput = completed deliveries per 100 simulation steps.')
        st.warning('Limited experiment: 12 tasks per run, three fixed seeds per configuration. The workload is fixed, not proportional to team size. Conservative reservations may cause waiting or deadlocks in other scenarios; results do not prove general scalability or safety.')

elif page == 'MADQN optimization':
    heading('09 / LEARNING LAB','MADQN optimization','Separate Double DQN fine-tuning · saved checkpoints · matched evaluation')
    st.info('Fine-tuning uses the original 16-input, 5-action shared network, environment and rewards. No A* guidance or recovery is used. The original checkpoint and existing modules remain unchanged.')
    st.caption('The best checkpoint is selected using the original training layout, not the four held-out starting configurations. All evaluations use greedy inference and the same 110-step limit.')
    if not learning_lab.CANDIDATE.is_file() or not learning_lab.HISTORY.is_file():
        st.warning('Candidate checkpoint or training history missing. Place the supplied files beside app_v7.py.')
    else:
        history=json.loads(learning_lab.HISTORY.read_text(encoding='utf-8'))
        a,b,c=st.columns(3)
        st.caption(f"Training seed: {history['seed']}. Checkpoint selected by deliveries, then steps, then reward on the training layout.")
        a.metric('Additional training episodes',history['episodes'])
        b.metric('Selected episode',history['selected_episode'])
        c.metric('Holdout scenarios',len(learning_lab.HOLDOUT))
        if st.button('Run MADQN evaluation',type='primary'):
            try:
                with st.spinner('Evaluating both saved policies…'):
                    st.session_state.learning_rows=learning_lab.compare()
            except Exception as exc:
                st.session_state.pop('learning_rows',None)
                st.error(f'Evaluation failed: {exc}')
        rows=st.session_state.get('learning_rows')
        if rows:
            st.subheader('Matched evaluation results')
            st.dataframe(rows,hide_index=True)
            a,b=st.columns(2)
            for col,label in zip((a,b),('Original MADQN','Fine-tuned MADQN')):
                group=[r for r in rows if r['Policy']==label]
                with col:
                    st.markdown(f'**{label}**')
                    st.metric('Original layout deliveries',f"{group[0]['Deliveries']}/3")
                    st.metric('Original layout steps',group[0]['Steps'])
                    st.metric('Holdout deliveries',f"{sum(r['Deliveries'] for r in group[1:])}/12")
            fig=go.Figure()
            for label,color in [('Original MADQN','#ef9934'),('Fine-tuned MADQN','#20a77c')]:
                group=[r for r in rows if r['Policy']==label]
                fig.add_trace(go.Bar(name=label,x=[r['Scenario'] for r in group],y=[r['Deliveries'] for r in group],marker_color=color))
            fig.update_layout(title='Deliveries by scenario',barmode='group',yaxis=dict(range=[0,3.5],dtick=1),height=360,legend=dict(orientation='h',y=-.2))
            st.plotly_chart(fig,width='stretch')
            st.download_button('Download MADQN evaluation (CSV)',learning_lab.csv_results(rows),file_name='madqn_optimization.csv',mime='text/csv')
        st.subheader('Recorded training history')
        h=history['history']
        fig=go.Figure(go.Scatter(x=[r['Episode'] for r in h],y=[r['Training reward'] for r in h],mode='lines',line=dict(color='#3478f6',width=1)))
        fig.update_layout(title='Training reward (exploratory episodes)',xaxis_title='Episode',yaxis_title='Reward',height=330)
        st.plotly_chart(fig,width='stretch')
        st.warning('Original layout results are in-sample. Holdouts change only initial robot positions, not tasks or map. A single training seed and four holdout scenarios do not establish generalization. Blocked moves are counted separately from actual collisions. The original policy remains the default in Live simulation and Performance comparison.')
        st.caption('Optional reproducible training: python madqn_optimization.py --train --episodes 300 --seed 42. This rewrites the separate candidate and training history, not the original checkpoint. Training is never started by opening this dashboard.')

elif page == 'Performance comparison':
    st.session_state.running = False
    heading('04 / PERFORMANCE LAB','Algorithm performance comparison','Matched pickup-and-delivery experiment · fresh runs · no retraining')
    st.info('Common scenario: original 10 × 10 warehouse, three robots, identical pickup and delivery tasks, fixed starting positions, no moving obstacles. A* means coordinated space-time A* for actual deliveries, not the navigation demo.')
    st.caption('The three primary runs share a 110-step ceiling. Hybrid switches to the original Robot 2 recovery after 100 MADQN steps. The original 100-step MADQN run is shown separately for reference.')
    if st.button('Run benchmark',type='primary'):
        try:
            with st.spinner('Running fresh deterministic episodes…'):
                st.session_state.benchmark_rows = benchmark.run_benchmark(model())
        except Exception as exc:
            st.session_state.pop('benchmark_rows',None)
            st.error(f'Benchmark failed: {exc}')
    rows = st.session_state.get('benchmark_rows')
    if not rows:
        st.caption('Click Run benchmark to calculate the results from the saved model and simulation environment.')
    else:
        primary = rows[:3]
        c1,c2,c3 = st.columns(3)
        c1.metric('Algorithms compared',len(primary))
        c2.metric('Common step ceiling',benchmark.BUDGET)
        c3.metric('Tasks per episode',primary[0]['Tasks'])
        st.subheader('Measured results')
        st.dataframe(rows,hide_index=True)
        st.caption('Robot moves = sum of all robots’ Manhattan displacement over executed steps. Observed conflicts count actual same-cell/swap outcomes; blocked attempts are not counted. Reward is cumulative under the recovered environment; hybrid combines both phases and uses a restored episode.')
        colors = ['#3478f6','#ef9934','#20a77c']
        def metric_plot(key, title, upper=None):
            fig = go.Figure(go.Bar(x=[r['Algorithm'] for r in primary],y=[r[key] for r in primary],marker_color=colors,text=[r[key] for r in primary],textposition='outside',cliponaxis=False))
            fig.update_layout(title=title,height=345,margin=dict(l=42,r=20,t=60,b=80),showlegend=False,paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',xaxis=dict(tickangle=-12),yaxis=dict(rangemode='tozero',range=upper))
            return fig
        a,b = st.columns(2)
        a.plotly_chart(metric_plot('Success (%)','Delivery success (%)',[0,115]),width='stretch')
        b.plotly_chart(metric_plot('Steps','Executed simulation steps',[0,125]),width='stretch')
        a,b = st.columns(2)
        a.plotly_chart(metric_plot('Robot moves','Total robot movements'),width='stretch')
        b.plotly_chart(metric_plot('Observed conflicts','Observed conflicts',[0, max(1,max(r['Observed conflicts'] for r in primary)+1)]),width='stretch')
        st.subheader('Original policy reference')
        reference = rows[3]
        st.write(f"100-step MADQN: {reference['Deliveries']}/{reference['Tasks']} deliveries, {reference['Steps']} steps, reward {reference['Reward']}.")
        st.download_button('Download measured results (CSV)',benchmark.csv_results(rows),file_name='multirobot_benchmark_v6.csv',mime='text/csv')
        st.warning('Research limitation: one deterministic static-map scenario, not a statistical evaluation or general safety guarantee. Hybrid recovery is Robot 2-specific and includes a state-restoring reset. DQN is not benchmarked because no separate verified trained checkpoint is available. No simulated steps are interpreted as wall-clock runtime.')

elif page == 'Advanced metrics':
    heading('10 / PERFORMANCE DIAGNOSTICS','Advanced performance metrics','Matched algorithms · timing · task latency · conflict diagnostics')
    st.info('Four methods on the original static layout, identical tasks and 110-step budget. Fine-tuned MADQN is evaluated on its training layout; hybrid remains Robot 2-specific. No retraining.')
    repeats=st.slider('Timing repetitions',1,5,3)
    if st.button('Run advanced benchmark',type='primary'):
        try:
            with st.spinner('Running matched simulations…'):
                st.session_state.advanced_rows=metrics_lab.run_comparison(repeats)
        except Exception as exc:
            st.session_state.pop('advanced_rows',None); st.error(str(exc))
    rows=st.session_state.get('advanced_rows')
    if rows:
        st.subheader('Measured algorithm efficiency')
        st.dataframe(rows,hide_index=True)
        for a,b in [('Deliveries per 100 steps','Moves per delivery'),('Median compute (s)','Mean completed delivery steps')]:
            for col,key in zip(st.columns(2),(a,b)):
                fig=go.Figure(go.Bar(x=[r['Algorithm'] for r in rows],y=[r[key] for r in rows],marker_color=['#3478f6','#ef9934','#20a77c','#8064c7']))
                fig.update_layout(title=key,height=350,showlegend=False,xaxis=dict(tickangle=-15),yaxis=dict(rangemode='tozero'))
                col.plotly_chart(fig,width='stretch')
        st.download_button('Download advanced benchmark (CSV)',metrics_lab.csv_results(rows),file_name='advanced_metrics.csv',mime='text/csv')
        st.caption('Timing includes simulation initialization and execution, not checkpoint loading or rendering. Median of deterministic repeats on this computer; not independent statistical trials. Mean completed delivery steps excludes unfinished tasks; interpret alongside success rate. Blocked moves are not equivalent to collisions avoided. Blank means not measured.')
    st.divider()
    st.subheader('Online dispatch safety diagnostics')
    scenario=st.radio('Diagnostic scenario',['Original dynamic tasks','Shared pickup contention'],horizontal=True)
    st.caption('Independent A* proposals ignore other robots and reservations. Compare potential same-cell and edge-swap pairs with the actual executed transitions. A proposal pair not realized is a counterfactual indicator, not a proven real-world collision prevented.')
    if st.button('Run safety diagnostics'):
        st.session_state.diagnostic_result=(scenario,metrics_lab.dynamic_diagnostics(scenario=='Shared pickup contention'))
    result=st.session_state.get('diagnostic_result')
    if result and result[0]==scenario:
        totals,jobs,trace=result[1]
        a,b,c,d=st.columns(4)
        a.metric('Deliveries',f"{totals['Deliveries']}/{totals['Tasks']}")
        b.metric('Independent proposal conflict pairs',totals['Independent proposal conflict pairs'])
        c.metric('Proposal pairs not realized',totals['Proposal pairs not realized'])
        d.metric('Observed conflict pairs',totals['Observed conflict pairs'])
        st.write(f"Steps: {totals['Steps']} · Active waits: {totals['Active waits']} · Safety stops: {totals['Safety stops']}")
        st.subheader('Task timing (simulation steps)')
        st.dataframe(jobs,hide_index=True)
        st.download_button('Download task timing (CSV)',metrics_lab.csv_results(jobs),file_name='task_timing.csv',mime='text/csv')
        st.download_button('Download conflict trace (CSV)',metrics_lab.csv_results(trace),file_name='conflict_trace.csv',mime='text/csv')
    st.warning('Safety diagnostics apply to discrete grid transitions only. The shared-pickup scenario is a separate constructed stress case, not a result from the original notebook.')

elif page=='Saved notebook results':
    st.session_state.running=False
    heading('05 / RESEARCH ARCHIVE','Research results archive','Original saved outputs, not recalculated. Python source is hidden.')
    try: cells=notebook()
    except Exception as e: st.error(str(e));st.stop()
    entries=[(i,c) for i,c in enumerate(cells) if c.get('outputs')]
    def label(i):
        source=''.join(cells[i].get('source',[])); first=next((l.strip().lstrip('# ') for l in source.splitlines() if l.strip()),'Output')
        return f'{i+1:03d} · {first[:100]}'
    kind=st.radio('Show',['Visual results','All saved outputs','Saved images','Saved HTML / animations','Jupyter widgets'],horizontal=True)
    types={'Visual results':{'image/png','image/jpeg','text/html','application/vnd.jupyter.widget-view+json'},'Saved images':{'image/png','image/jpeg'},'Saved HTML / animations':{'text/html'},'Jupyter widgets':{'application/vnd.jupyter.widget-view+json'}}
    if kind in types:
        entries=[(i,c) for i,c in entries if any(set(o.get('data',{})) & types[kind] for o in c['outputs'])]
    search=st.text_input('Find a result',placeholder='e.g. animation, CELL 150, benchmark')
    if search.strip():
        entries=[(i,c) for i,c in entries if search.casefold().strip() in label(i).casefold() or search.casefold().strip() in ''.join(c.get('source',[])).casefold()]
    st.caption(f'{len(entries)} matching notebook cells')
    if not entries:
        st.info('No matching results. Change the filter or search.')
        st.stop()
    choice=st.selectbox('Notebook result', [i for i,c in entries],format_func=label)
    allow_html=st.checkbox('Enable saved interactive HTML for this view (only if you trust the notebook)',value=False)
    for o in cells[choice]['outputs']:
        data=o.get('data',{}); typ=o.get('output_type')
        if 'application/vnd.jupyter.widget-view+json' in data:
            st.warning('Original Jupyter widget requires a Jupyter kernel. Its controls are not replayed from saved output. Use Live simulation for the rebuilt controls.')
        elif 'image/png' in data: st.image(base64.b64decode(''.join(data['image/png'])))
        elif 'image/jpeg' in data: st.image(base64.b64decode(''.join(data['image/jpeg'])))
        elif 'text/html' in data:
            if allow_html: components.html(''.join(data['text/html']),height=760,scrolling=True)
            else: st.info('Saved HTML/animation available. Enable the checkbox to render it.')
        elif typ=='stream': st.text(''.join(o.get('text',[])))
        elif typ=='error': st.code('\n'.join(o.get('traceback',[])),language=None)
        elif 'text/plain' in data: st.text(''.join(data['text/plain']))

else:
    st.session_state.running=False
    heading('06 / DOCUMENTATION','Project notes','Methods, sources and limitations of the research demonstrator.')
    st.markdown('''**Source:** MultiRobot_Project_Cell196.ipynb · 259 cells in the supplied version.

**V7:** consolidated entry point and module overview; Original simulation modules remain unchanged; a new online dispatch module was added. Run `python test_v7.py` for deterministic regression tests.

- A* demo: recovery cell 143, map from cells 179/182, movement from cell 190. Two blocked goal cells were cleared in the original demonstration copy; the training map remains unchanged.
- MADQN: saved model selected in cell 174, original environment from cell 143, greedy inference as in cell 147. Observed conflicts count actual same-cell/swap outcomes, not blocked attempts.
- Archive: previously saved plots, logs and animations. Jupyter widgets require their own kernel; saved animations remain archived.
- Performance comparison: new V6 matched static pickup-and-delivery benchmark, using the recovered environment and V3/V5 planning logic; shared 110-step ceiling, separate original 100-step reference.\n- Moving obstacles: CELL 131 coordinated deliveries and CELL 152 Robot 2 navigation; fixed original schedules, with separate metrics for each experiment.
- Task auction: CELL 106/137 Manhattan bids and CELL 140 A* route planning, separate from live simulation. Equal bids use a deterministic robot-name tie-break.
- Hybrid: CELL 147 policy followed by CELL 149C/149D recovery for Robot 2 only, using a fresh environment with restored positions, carrying flags and completion flags. Total steps include both phases. This is not a separate multi-episode benchmark.
- Dynamic tasks: new online A* dispatch experiment with queued arrivals, priority auctions, conservative next-cell reservations and moving obstacles. Does not invoke MADQN.
- Scalability: online auction + A* with 3, 5 or 10 robots, 10/15/20-cell-square warehouses, 12 tasks and three fixed seeds per configuration. No MADQN retraining.
- MADQN optimization: separate Double DQN fine-tuning and matched evaluation on the original layout and four alternative starts. Original checkpoint remains the default; no A* guidance is used.
- No notebook execution, no weight modification and no model training occurs when opening this app.
- This is a research demonstration, not an industrial robot safety controller.''')
