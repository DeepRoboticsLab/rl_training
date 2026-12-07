"""Build an auditable research/experiment report and standalone scientific plot."""
import argparse
import html
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent.parent


def main():
    p=argparse.ArgumentParser();p.add_argument('--selected',default='pending')
    p.add_argument('--validation',default='round114_final')
    p.add_argument('--output',default=str(ROOT/'round114/report'));a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    study=json.loads((ROOT/'round114/sota_review.json').read_text())
    audit=json.loads((ROOT/'results/round114_screen/audit.json').read_text())
    policies=audit['policies']
    order=[x for x in ['original','v110','v113','round114_initial','round114_coverage50',
        'round114_coverage199','round114_smooth199','round114_combined199'] if x in policies]
    labels=[x.replace('round114_','') for x in order]
    fig,axes=plt.subplots(2,3,figsize=(16,8),layout='constrained')
    quantities=[('requested_axis_min_mean','Minimum mean Y velocity','m/s'),
        ('std','Mean temporal Y standard deviation','m/s'),
        ('torque2_no_falls','Mean sum of squared motor torque','Nm²; not temperature'),
        ('leg_step_p99_mean','Mean P99 leg target step','rad / 20 ms'),
        ('drift','Mean absolute cross-axis X drift','m/s'),
        ('hotspot','Largest pooled motor RMS','Nm; not temperature')]
    for ax,(key,title,unit) in zip(axes.flat,quantities):
        values=[]
        for tag in order:
            y=policies[tag]['axes']['y']
            values.append(y['mean_temporal_std'][1] if key=='std' else
                y['mean_absolute_drift'][0] if key=='drift' else
                max(y['pooled_motor_rms_nm']) if key=='hotspot' else y.get(key,np.nan))
        ax.bar(np.arange(len(order)),values,color=['#8f9aa5' if tag=='original' else '#2784a4' for tag in order])
        ax.set_xticks(np.arange(len(order)),labels,rotation=28,ha='right');ax.set_title(title)
        ax.set_ylabel(unit);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        if key=='requested_axis_min_mean':ax.axhline(.05,color='#b14035',linestyle='--',label='command0.05');ax.legend()
    fig.suptitle('S10 paired development cases: Y direction\nFactory has no useful Y response here; these are simulation proxies',fontsize=13)
    fig.savefig(out/'development_comparison.png',dpi=170);plt.close(fig)
    methods=[]
    for source in study['sources']:
        method=source.get('s10_adaptation',source.get('s10_decision',''))
        methods.append('<tr><td><a href="'+html.escape(source['url'])+'">'+html.escape(source['title'])+'</a><br>'+
            html.escape(source['status'])+'</td><td>'+html.escape(source['method'])+'</td><td>'+html.escape(method)+
            '<br>'+html.escape(source.get('limits',''))+'</td></tr>')
    rows=[]
    for tag in order:
        item=policies[tag];y=item['axes']['y']
        rows.append('<tr><td>'+html.escape(tag)+'</td><td>'+str(item['n'])+'</td><td>'+str(len(item['falls']))+
            '</td><td>'+str(len(item['nonresponses']))+'</td><td>'+format(y['requested_axis_min_mean'],'.5f')+
            '</td><td>'+format(y['mean_temporal_std'][1],'.5f')+'</td><td>'+format(y['torque2_no_falls'],'.2f')+
            '</td><td>'+html.escape(', '.join(item['falls']) or '无')+'</td></tr>')
    extra=[];validation=ROOT/'results'/a.validation
    if (validation/'audit.json').exists():
        final=json.loads((validation/'audit.json').read_text())
        c=final['y103']['candidate']['y'];old=final['y103']['v110']['y'];terrain=final['terrain300']
        axis_rows=[]
        for axis,v in final['axes33_each']['candidate'].items():
            axis_rows.append('<tr><td>'+axis+'</td><td>'+str(v['n'])+'</td><td>'+str(v['positive_requested_direction'])+
                '</td><td>'+str(v['engineering_response_above_001'])+'</td><td>'+format(v['requested_axis_min_mean'],'.6f')+
                '</td><td>'+str(len(v['falls']))+'</td></tr>')
        extra.append('<h2>冻结后的独立验证</h2><p>103组侧移：正向响应 '+str(c['positive_requested_direction'])+
            '/103，内部&gt;0.01筛查 '+str(c['engineering_response_above_001'])+'/103，摔倒 '+str(len(c['falls']))+
            '。侧移均速 '+format(c['mean_velocity'][1],'.6f')+'m/s，Y速度STD '+format(c['mean_temporal_std'][1],'.6f')+
            'm/s，平均绝对X漂移 '+format(c['abs_mean_velocity'][0],'.6f')+'m/s。</p>'+
            '<table><tr><th>额外轴</th><th>用例</th><th>正向响应</th><th>内部&gt;0.01</th><th>最小均速</th><th>摔倒</th></tr>'+''.join(axis_rows)+'</table>')
        effects=final['paired_random_seed_effects_vs_v110'];effect_rows=[]
        for name,v in effects.items():
            effect_rows.append('<tr><td>'+name+'</td><td>'+format(v['paired_mean_delta'],'.7g')+'</td><td>'+html.escape(str(v['bootstrap_95pct_mean_delta']))+'</td><td>'+str(v['n'])+'</td></tr>')
        extra.append('<p>对相同且双方未摔倒的随机种子做配对比较；下表为“候选减v110”，这些指标越低越好。置信区间来自10000次配对自助抽样。</p><table><tr><th>指标</th><th>均值差</th><th>95%区间</th><th>配对数</th></tr>'+''.join(effect_rows)+'</table>')
        if effects['Y_velocity_std_mps']['bootstrap_95pct_mean_delta'][0]>0.:
            extra.append('<p class="note">该候选提升了压力测试稳定性，但独立验证中的侧移速度波动增大，尚不能采用为达标版本。动作平滑正则并未自动改善闭环机体波动，下一轮需直接优化机体速度目标。</p>')
        extra.append('<p>官方300条件：候选首次越障 '+str(terrain['crossed'])+'，完成 '+str(terrain['finished'])+'，失败 '+str(terrain['failed'])+
            '；原厂对应为73、73、1。原厂通过项丢失 '+str(len(terrain['lost_factory_crossings']))+'，新增失败 '+str(len(terrain['new_failures_vs_factory']))+
            '。与v110比较丢失首次越障项 '+html.escape(str(terrain['lost_v110_crossings']))+'，全部物理初态哈希一致。</p>')
        extra.append('<p>单关节负载未全面改善：同条件最大单电机RMS增量（相对v110）为 '+format(final['paired_single_motor_load']['max_individual_motor_rms_increase_v110_nm'],'.4f')+
            'Nm。完整逐关节与逐例数据见 <code>'+a.validation+'/joint_loads.csv</code> 和 <code>audit.json</code>。</p>')
    for group,path in [('独立留出侧移',validation/'y/metrics.json'),
        ('独立留出三轴',validation/'axes/metrics.json'),
        ('动态回归',validation/'dynamics/metrics.json')]:
        if path.exists():
            data=json.loads(path.read_text())
            extra.append('<h3>'+group+'</h3><p>记录 '+str(len(data))+' 条。原始文件：'+html.escape(str(path.relative_to(ROOT)))+'</p>')
    content='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>S10 任务1：SOTA 调研与消融</title>
<style>body{font:16px/1.7 system-ui,sans-serif;max-width:1240px;margin:36px auto;padding:0 24px;color:#182b36}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ccd6dc;padding:9px;text-align:left;vertical-align:top}th{background:#ecf2f5}img{max-width:100%}.note{background:#fff3d5;padding:16px}code{background:#eef3f5;padding:2px 5px}</style>
<h1>S10 任务1：SOTA 调研与消融</h1><p>日期：2026-12-06。候选：SELECTED。状态：未发布，PR 和社区保持不更新。</p>
<p class="note">这是离线仿真研发记录。未连接真机，未记录实际关节温度，未完成官方验收。负载代理、速度标准差和目标突变量均不能代替官方温升与步态验收。</p>
<h2>始终对齐的目标</h2><p>以<a href="https://developer.deeprobotics.cn/community/t/1-20-000-s10/336">官方任务1</a>为准：三个单轴 +0.05 指令实际产生对应正向运动；同条件越障、步态平顺与观感、实测关节温升均不劣于未修改原厂。帖子未给出数值跟踪误差容差。内部 &gt;0.01 的运动筛查阈值只是工程门槛。</p>
<h2>论文与采用方式</h2><p>不同机器人、速度和评价场景没有统一的 S10 最优排名；这里采用相关领先方法的可验证部分，并做本机消融。</p>
<table><tr><th>一手来源</th><th>原方法</th><th>S10 采用与边界</th></tr>METHODS</table>
<h2>实现与控制变量</h2><p>从 v110 原厂衍生网络继续微调，已有 66 列输入权重和全部隐藏/输出权重精确继承；新增 16 列扭矩权重为零。外部仍为 SDK76，内部为82。原厂、X 校准、资格判断分支冻结。新增特征来自已有传感输入，没有新传感器。</p>
<p>覆盖基线、平滑、平滑加热点三组均为相同起点、种子264114、256环境、20次评论器预热与180次策略更新。使用官方地形族，80%平地，载荷/质心/摩擦/噪声随机化和重复扰动；物理2ms，策略20ms。三轴等概率采样，80%非零目标为0.05，另有站立及轴切换。</p>
<p>单独评估未微调的 initial，避免把恢复逻辑收益归因给训练。coverage50 为早期检查点；三组199为相同训练预算终点。选模用例包含既有失败，因此不是最终独立留出集。</p>
<h2>同条件开发对照</h2><img src="development_comparison.png" alt="同条件开发集侧移响应、波动、负载和目标突变量对照">
<table><tr><th>模型</th><th>用例</th><th>摔倒</th><th>运动筛查未通过</th><th>最小Y均速</th><th>Y时序STD均值</th><th>τ²总和均值</th><th>失败清单</th></tr>ROWS</table>
<p>完整逐例结果和条件：<code>results/round114_screen/</code>。表中负载只汇总未摔倒的侧移用例；跨模型负载变化另在 audit.json 中对相同未摔倒配对比较。原厂在这些Y用例基本不动，原厂低波动不能解读为满足运动目标。任何单关节负载增加都保留在审计中。</p>
EXTRA
<h2>复现入口</h2><p><code>round114/ablation_queue.sh</code> 顺序训练；<code>export_sota.py</code> 导出与数值校验；<code>screen_models.py</code> 开发配对；<code>launch_matrix.sh</code> 官方五地形×三难度×五指令×二载荷×二摩擦，共300例；<code>round112/validate_final.py</code> 与 <code>validate_dynamics.py</code> 独立物理留出和长时回归；<code>verify_sdk.py</code> 离线原生SDK状态/目标对照。</p>
<p>各模型有初始权重误差、模型SHA、训练环境、三轴覆盖和完整损失记录。正式的真机待验项保存在 <code>round112/physical_verification_pending.json</code>。当前发布版本仍是v110；本报告中的实验没有推送。</p></html>'''
    content=content.replace('SELECTED',html.escape(a.selected)).replace('METHODS',''.join(methods))
    content=content.replace('ROWS',''.join(rows)).replace('EXTRA',''.join(extra))
    (out/'report.html').write_text(content,encoding='utf-8')
    print(str(out/'report.html'))


if __name__=='__main__':main()
