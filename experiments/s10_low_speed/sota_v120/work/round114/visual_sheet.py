"""Extract raw video samples over a full gait cycle for visual QA."""
from pathlib import Path
import subprocess
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parent.parent
folder=ROOT/'results/round114_final/visual'
out=ROOT/'round114/report';out.mkdir(exist_ok=True,parents=True)
sheet=Image.new('RGB',(1920,540),'white');draw=ImageDraw.Draw(sheet)
for row,mode in enumerate(['y','yaw']):
    for column,t in enumerate([8.,8.3,8.6,8.9,9.2,9.5]):
        target=out/(mode+'_'+str(column)+'.png')
        subprocess.run(['ffmpeg','-y','-loglevel','error','-ss',str(t),'-i',str(folder/('candidate_'+mode+'.mp4')),
            '-frames:v','1',str(target)],check=True)
        frame=Image.open(target).convert('RGB').resize((320,240))
        sheet.paste(frame,(column*320,row*270+25))
        draw.text((column*320+8,row*270+5),f'{mode}  t={t:.2f}s',fill='black')
sheet.save(out/'gait_cycle_sheet.png')
print(str(out/'gait_cycle_sheet.png'))
