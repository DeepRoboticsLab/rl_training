from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
colors={'factory':'#777777','assist':'#2563eb','coordination':'#15956b','v120':'#c0392b'}
names={'factory':'Factory','assist':'Deadzone assist','coordination':'Explicit coordination','v120':'Current v120'}
fig,axes=plt.subplots(3,1,figsize=(11,9),layout='constrained')
for mode,color in colors.items():
    nominal=np.load(HERE/'matched_standard'/f'{mode}_y_nominal.npy')
    window=nominal[(nominal[:,0]>=15)&(nominal[:,0]<=25)]
    axes[0].plot(window[:,0],window[:,2],label=names[mode],color=color,linewidth=1)
    axes[1].plot(window[:,0],window[:,3],color=color,linewidth=1)
    threshold=np.load(HERE/'matched_extended'/f'{mode}_y_threshold_switch.npy')
    axes[2].plot(threshold[:,0],threshold[:,2],color=color,linewidth=.9)
axes[0].axhline(.05,color='#222222',linestyle='--',linewidth=1,label='SI target')
axes[0].set(title='Nominal lateral +0.05 m/s: identical initial physics and actuator limits',ylabel='Body lateral velocity (m/s)')
axes[0].legend(loc='upper right',ncol=3,fontsize=9)
axes[1].axhline(0,color='#222222',linestyle='--',linewidth=1)
axes[1].set(title='Yaw cross-axis response during nominal lateral motion',ylabel='Body yaw rate (rad/s)')
axes[2].plot([6,24,24,44],[.074,.074,.076,.076],'k--',linewidth=1)
axes[2].axvline(24,color='#999999',linewidth=.7)
axes[2].set(title='Lateral command switch across the coordination threshold: +0.074 to +0.076 m/s',ylabel='Body lateral velocity (m/s)')
for ax in axes:
    ax.set_xlabel('Simulation time (s)');ax.grid(alpha=.18)
fig.savefig(HERE/'comparison.png',dpi=150)
print('PLOT_COMPLETE',HERE/'comparison.png')
