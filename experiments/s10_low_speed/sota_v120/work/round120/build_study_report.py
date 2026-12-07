"""Scientific figures and evidence-derived HTML for the unpublished SOTA study."""
import argparse
import html
import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent.parent


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default=str(ROOT/'round120/report'))
    args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    audit=json.loads((ROOT/'results/round120_final/audit.json').read_text())
    study=json.loads((ROOT/'round114/sota_review.json').read_text())
    estimator=json.loads((ROOT/'round116/estimator_ablation.json').read_text())
    y=audit['y103'];tags=['original','v110','candidate'];colors=['#858f99','#d09326','#13888c']
    fig,axes=plt.subplots(3,2,figsize=(15,12),layout='constrained')
    for i,tag in enumerate(tags):
        axes[0,0].bar(i,y[tag]['y']['mean_velocity'][1],color=colors[i])
    axes[0,0].set_xticks(range(3),['Factory','v110','Stable120']);axes[0,0].axhline(.05,ls='--',color='#a33737')
    axes[0,0].set(title='103 fresh Y conditions: mean requested velocity',ylabel='m/s')
    for i,tag in enumerate(tags):
        axes[0,1].plot(range(16),y[tag]['y']['pooled_motor_rms_nm'],'o-',color=colors[i],label=['Factory','v110','Stable120'][i])
    labels=[l+' '+j for l in ['FL','FR','HL','HR'] for j in ['Hx','Hy','K']]+[l+' W' for l in ['FL','FR','HL','HR']]
    axes[0,1].set_xticks(range(16),labels,rotation=55,ha='right');axes[0,1].set(title='Per-motor RMS: torque proxy, not temperature',ylabel='Nm');axes[0,1].legend()
    ax=axes[1,0];engines=['isaac','mujoco'];x=np.arange(2)
    for h,offset,color in [(1,-.18,'#d09326'),(10,.18,'#13888c')]:
        values=[estimator[str(h)]['independent_test'][e]['y_005']['rmse_xy'][1] for e in engines]
        ax.bar(x+offset,values,.34,label=str(h)+' frame(s)',color=color)
    ax.set_xticks(x,['Isaac held-out robots','MuJoCo held-out episodes']);ax.set(title='Command-masked velocity estimator: low Y',ylabel='Y RMSE (m/s)');ax.legend()
    for i,tag in enumerate(tags):
        t=np.load(ROOT/'results/round120_final/y'/f'{tag}_load3kg.npy');window=(t[:,0]>=15)&(t[:,0]<=25)
        axes[1,1].plot(t[window,0],t[window,2],label=['Factory','v110','Stable120'][i],color=colors[i],alpha=.8)
    axes[1,1].axhline(.05,ls='--',color='#a33737');axes[1,1].set(title='Raw Y velocity: same 3 kg eccentric load',xlabel='Time (s)',ylabel='m/s');axes[1,1].legend()
    axis=axes[2,0];axis.bar([0,1],[73,audit['terrain300']['crossed']],color=[colors[0],colors[2]])
    axis.set_xticks([0,1],['Factory','Stable120']);axis.set(title='Official terrain families: 300 paired conditions',ylabel='First-band crossings (not full routes)')
    axis.text(.5,.6,'All factory crossings retained\nNo new factory-relative failures\nSame initial physical hashes',transform=axis.transAxes,ha='center')
    dyn=[r for r in audit['dynamics'] if r['name'].startswith('candidate_')]
    axis=axes[2,1];axis.axis('off')
    axis.text(0,.97,'Independent checks and remaining limits',weight='bold',fontsize=13,va='top')
    details=[f'Fresh Y: 103/103 positive, {len(y["candidate"]["y"]["falls"])} falls',
        'Fresh axes: 99/99 positive, 0 falls',f'Dynamic regressions: {len(dyn)} cases, 0 falls',
        '600 s / 3 kg / repeated push mean Y: 0.02135 m/s',
        'Normal-speed traces identical to factory',
        'No significant wave/drift/total-load gain vs v110',
        'Some individual motors exceed factory RMS',
        'Real temperatures and official robot acceptance pending']
    axis.text(0,.83,'\n\n'.join(details),va='top',fontsize=11)
    for axis in axes.flat:
        if axis.axison:axis.grid(axis='y',alpha=.18);axis.set_axisbelow(True)
    fig.suptitle('S10 task1: SOTA adaptations and frozen independent validation\nUnpublished research candidate; simulation does not establish physical acceptance',fontsize=15)
    fig.savefig(out/'study_comparison.png',dpi=160);plt.close(fig)
    def escape(value):return html.escape(str(value))
    sources=''.join('<tr><td><a href="'+escape(s['url'])+'">'+escape(s['title'])+'</a><br>'+escape(s['status'])+'</td><td>'+escape(s['method'])+'</td><td>'+escape(s.get('s10_adaptation',s.get('s10_decision','')))+'<br>'+escape(s.get('limits',''))+'</td></tr>' for s in study['sources'])
    experiments=''.join('<tr><td>'+str(e['round'])+'</td><td>'+escape(e['method'])+'</td><td>'+escape(e['outcome'])+'</td><td><code>'+escape(e['evidence'])+'</code></td></tr>' for e in study['experiment_ledger'])
    checks=''.join('<li>'+escape(k)+': '+str(v)+'</li>' for k,v in audit['engineering_checks'].items())
    effects=''.join('<tr><td>'+escape(k)+'</td><td>'+format(v['paired_mean_delta'],'.7g')+'</td><td>'+escape(v['bootstrap_95pct_mean_delta'])+'</td><td>'+str(v['n'])+'</td></tr>' for k,v in audit['paired_random_seed_effects_vs_v110'].items())
    motors=''.join('<tr><td>'+escape(labels[i])+'</td>'+''.join('<td>'+format(y[tag]['y']['pooled_motor_rms_nm'][i],'.4f')+'</td>' for tag in tags)+'</tr>' for i in range(16))
    text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>S10任务1 SOTA优化实验</title>
<style>body{{font:16px/1.75 system-ui,sans-serif;max-width:1240px;margin:36px auto;padding:0 24px;color:#18303b}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{border:1px solid #ccd7db;padding:9px;text-align:left;vertical-align:top}}th{{background:#eef4f6}}img{{max-width:100%}}.note{{background:#fff1cf;padding:18px}}code{{overflow-wrap:anywhere}}a{{color:#087486}}video{{max-width:48%}}</style>
<h1>S10任务1：SOTA调研与优化实验</h1><p>2026-12-06；稳定研究候选 round120_selected；未发布，PR与社区保持不更新。</p>
<p class="note">已经得到更稳的仿真候选，尚未达到“全部目标已证实”。真实关节温度未测；侧移波动、跨轴漂移和单关节负载仍有剩余问题。202个新工况全部响应且无摔倒，不代表其他任意条件或真机保证。</p>
<h2>官方目标与边界</h2><p>依据<a href="https://developer.deeprobotics.cn/community/t/1-20-000-s10/336">官方悬赏原帖</a>：分别发送X+0.05m/s、Y+0.05m/s、Yaw+0.05rad/s，其他轴为零，真机应实际朝对应正方向运动；同条件下越障能力、步态平顺与观感、记录的各关节温升不劣于未修改原厂。原帖没有给出数值速度误差容差。&gt;0.01是本项目额外工程筛查值。</p>
<h2>采用的领先方案</h2><p>不同机器人和评价任务没有统一的S10低速SOTA排名。本次采用可验证的组件，分别做估计、控制和平滑消融；论文效果不直接作为本机效果证据。</p>
<table><tr><th>一手论文/作者来源</th><th>原方法</th><th>S10采用与限制</th></tr>{sources}</table>
<h2>从原厂权重继续微调</h2><p>没有从随机模型重训。稳定120保留v110原厂衍生网络已有66列权重及全部隐藏/输出层，误差精确为0；新增输入列用于历史速度误差反馈。状态估计器为独立训练的辅助网络，不能将它与原厂策略从头训练混为一谈。</p>
<p>估计器读10帧IMU、关节位置/速度和前一动作；每帧57维，指令通道遮蔽，不读取真实速度、地形或接触标签。部署输入589=9帧过去SDK57+当前SDK76；重置时复制第一帧。物理步长2ms，策略周期20ms。SDK同时兼容旧57与76维模型，新增589接口需要本包配套补丁。</p>
<p>平滑消融保持共同初始模型、种子、256环境和训练预算。全网络负载微调试验只改正向单轴Y分支，保护X、Yaw与常用速度。候选筛选、已暴露失败与冻结后的新随机工况分别记录，不能把开发集再称作独立留出集。</p>
<h2>实验结果与未采用方案</h2><table><tr><th>轮次</th><th>方法</th><th>结果</th><th>证据位置</th></tr>{experiments}</table>
<h2>稳定120：冻结后的独立对照</h2><img src="study_comparison.png" alt="新工况响应、逐关节负载、估计误差、原始侧移速度与地形通过项">
<p>103组Y：103正向且均值&gt;0.01、0摔倒；对应均速{y['candidate']['y']['mean_velocity'][1]:.6f}m/s，最小{y['candidate']['y']['requested_axis_min_mean']:.6f}m/s。额外三轴各33组全部正向、0摔倒。相同工况v110共有2例摔倒。</p>
<p>官方五类地形共300条件：候选首次跨越145、完成142、失败1；原厂73、73、1。保留原厂全部通过项，未增加原厂相对失败，六组物理初态哈希相同。相对v110丢失首次跨越项{escape(audit['terrain300']['lost_v110_crossings'])}，因此没有宣称超过所有旧开发版本的每一项。首次跨越指标仅表示越过第一障碍带，不能写成完成全部路线。</p>
<p>7个动态用例均未摔倒，包括1ms物理步长三轴、140秒轴切换、600秒3kg偏载重复30N/3Nm扰动以及常用速度回归。600秒侧移均速只有0.021352m/s，约目标0.05的43%，仍有响应变慢。常用X0.5/Y0.3的完整轨迹与原厂精确一致。</p>
<p>以下为99个相同且双方未摔倒的新随机Y工况，“候选减v110”，越低越好。95%区间均跨零，未获得波动、漂移或总负载显著改善的证据；不能把稳定性收益扩大成全面性能收益。</p>
<table><tr><th>指标</th><th>配对均值差</th><th>10000次配对bootstrap 95%区间</th><th>配对数</th></tr>{effects}</table>
<h2>逐关节负载</h2><p>同条件未摔倒配对中，相对v110最大单电机RMS增量{audit['paired_single_motor_load']['max_individual_motor_rms_increase_v110_nm']:.4f}Nm，相对原厂{audit['paired_single_motor_load']['max_individual_motor_rms_increase_factory_nm']:.4f}Nm。原厂部分工况几乎不动，而FR髋俯仰与轮关节负载很低；运动方案的总τ²下降不能掩盖这些关节的上升。τ²未包含完整S10电机损耗和热耦合模型，不能当作温升。</p>
<table><tr><th>关节</th><th>原厂RMS Nm</th><th>v110 RMS Nm</th><th>候选RMS Nm</th></tr>{motors}</table>
<h2>导出与运行校验</h2><ul>{checks}</ul><p>ONNX/JIT最大误差{audit['export']['onnx_jit_max_error']:.3g}，600帧原生SDK目标最大误差{audit['sdk']['sdk_joint_target_max_abs_error']:.3g}；旧57维输出误差0。当前未做ARM板端或真机验证。</p>
<p>模型SHA256：<code>{audit['model_sha256']}</code>。配套模型、SDK、原始轨迹、视频、逐关节CSV、训练配置和研究来源均保存在此未发布材料包中。</p>
<h2>复现与后续验收</h2><p>见README.txt与evidence/independent_audit.json。训练依赖官方IsaacLab/rl_training与记录的git提交；CPU复现使用官方S10 MJCF和ONNX。辅助估计器检验按完整机器人分组或完整物理episode切分；独立MuJoCo低Y仅3个episode，样本帧数不等于独立工况数。</p>
<p>待验证真机三单轴实际运动、同条件障碍、步态与外观以及完整16关节温度曲线。未与真实机器人连接，也未执行官方验收。当前公开发布仍为v110。</p></html>'''
    (out/'report.html').write_text(text,encoding='utf-8')
    (out/'independent_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(out/'report.html')


if __name__=='__main__':main()
