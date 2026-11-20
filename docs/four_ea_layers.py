"""Render the Task 12 architecture figure from a reproducible Python source.
Run: python3 docs/create_architecture.py  (requires Pillow).
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1230
im = Image.new('RGB', (W, H), '#ffffff')
d = ImageDraw.Draw(im)

def font(size, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/' + name, size)

INK = '#14283b'
MUTED = '#43596b'
ACCENT = '#126b70'

def text(x, y, s, size=23, bold=False, color=INK):
    d.text((x,y), s, font=font(size,bold), fill=color)

def dashed(x0,y0,x1,y1,color):
    for x in range(x0,x1,15):
        d.line((x,y0,min(x+8,x1),y0),fill=color,width=2)
        d.line((x,y1,min(x+8,x1),y1),fill=color,width=2)
    for y in range(y0,y1,15):
        d.line((x0,y,x0,min(y+8,y1)),fill=color,width=2)
        d.line((x1,y,x1,min(y+8,y1)),fill=color,width=2)

def card(x,y,w,h,title,lines,tag=None,proposed=False):
    d.rounded_rectangle((x,y,x+w,y+h),radius=12,fill='#ffffff',outline=None if proposed else '#aebfc7',width=2)
    if proposed:
        dashed(x,y,x+w,y+h,'#8294a2')
    if tag:
        tw=int(d.textlength(tag,font=font(16,True)))+22
        d.rounded_rectangle((x+14,y+11,x+14+tw,y+37),radius=7,fill=ACCENT if not proposed else '#60798a')
        text(x+25,y+14,tag,16,True,'#ffffff')
    ty=y+45
    text(x+15,ty,title,25,True)
    for i,s in enumerate(lines):
        text(x+15,ty+37+i*27,s,21,False,MUTED)
    # Detect accidental overflow instead of silently clipping.
    assert ty+37+(len(lines)-1)*27+25 <= y+h, title
    for s in lines:
        assert d.textlength(s,font=font(21)) <= w-30,(title,s)
    assert d.textlength(title,font=font(25,True)) <= w-30,title

def lane(y, name, desc, color, cards):
    d.rounded_rectangle((32,y,1888,y+207),radius=14,fill=color)
    text(51,y+61,name,31,True)
    for i,s in enumerate(desc): text(52,y+107+i*25,s,20,False,MUTED)
    gap=16; left=250; w=(1888-left-18-gap*(len(cards)-1))//len(cards)
    for i,c in enumerate(cards): card(left+i*(w+gap),y+12,w,183,*c)

text(34,24,'TASK 12  /  ENTRY 1',21,True,ACCENT)
text(34,54,'Seller lead scoring | Four EA layers',43,True)
text(35,111,'Weekly batch prediction with human oversight  •  Prototype service v0.3',24,False,MUTED)

lane(155,'Business',['Who acts?'],'#e9f0f9',[
    ('Sales representatives',['Review ranked leads; choose', 'up to 60 discovery calls/week.','A person makes the decision.'],'DECISION OWNER',True),
    ('Sales manager',['Owns queue capacity and','reviews model/service health.','~300 incoming leads/week.'],'PROPOSED ROLE',True),
    ('Prioritisation policy', ['Rank weekly leads by score and', 'contact the highest-value leads', 'before lower-priority ones.'], 'BUSINESS RULE', True),
    ('Fallback process',['If scoring fails, retry or use','arrival-order prioritisation.','No automatic rejection of leads.'],'PROPOSED POLICY',True),
])
lane(372,'Data',['What is stored?'],'#e7f2ee',[
    ('Olist lead data',['8,000 leads; 842 deals.','Processed Parquet input.','Forward-in-time split.'],'01  INPUT'),
    ('Model artefact',['Logistic regression (Joblib).','Holdout AUPRC: 0.1752.','Jan–Mar fit; Apr–May test.'],'01 / 02  MODEL'),
    ('Predictions table',['Batch ID, lead ID, score,','origin, version, timestamp.','338 rows in weekly run.'],'02  DATABASE'),
    ('Files and metrics',['CSV, JSONL and .prom files.','Historical metrics retained','by Prometheus.'],'02 / 03  STORAGE'),
])
lane(589,'Application',['Which software?'],'#f0eef8',[
    ('lead_scoring',['Training, feature extraction,','data validation and tests.','Shared preprocessing.'],'01  PACKAGE'),
    ('Batch scoring',['Scores historical weekly leads.','338 leads; 0.0948 s scoring.','3,567 leads/s in benchmark.'],'02  SCORER'),
    ('Metrics exporter',['Reads batch_metrics.prom.','Exposes /metrics on 9108.','Prometheus scrapes every 5 s.'],'03  EXPORTER'),
    ('Grafana dashboard',['Count, batch duration,','throughput and distribution','of marketing origins.'],'03  DASHBOARD'),
])
lane(806,'Technology',['Where it runs?'],'#f8f0e4',[
    ('Local host',['Windows 11 / WSL2.','Ubuntu 24.04; Python 3.12.','Git version control.'],'RUNTIME'),
    ('Batch container',['seller-leads:0.3.','On-demand Docker job.','Full weekly run: 3.312 s.'],'CONTAINER'),
    ('PostgreSQL 18',['Database service in Compose.','Persistent db_data volume.','Retains previous batches.'],'DATABASE HOST'),
    ('Monitoring stack',['Docker Compose services:','exporter, Prometheus, Grafana.','Separate persistent volumes.'],'INFRASTRUCTURE'),
])

text(38,1031,'SYSTEM FLOW',21,True,ACCENT)
text(38,1067,'01  Prepare: Olist / Parquet → package → model artefact.',23,True)
text(38,1100,'02  Score: lead inputs + model → batch job → PostgreSQL and output files.',23)
text(990,1067,'03  Monitor: .prom file → exporter → Prometheus → Grafana.',22,True)
text(990,1100,'04  Act (proposed): ranked queue → sales representatives.',23)
d.line((38,1141,1882,1141),fill='#d7e0e3',width=2)
d.rounded_rectangle((40,1158,65,1181),radius=4,fill=ACCENT)
text(75,1157,'Component / flow labels',18,False,MUTED)
dashed(380,1158,405,1181,'#8294a2')
text(416,1157,'Dashed = proposed enterprise workflow, not deployed',18,False,MUTED)
text(38,1191,'Benchmark: 2–8 Apr 2018; scoring timer excludes database writes and container startup. Full run includes both.',20,False,MUTED)

output = Path(__file__).resolve().with_name('four_ea_layers.png')
im.save(output, dpi=(160,160))
print(f'Saved {output}')
