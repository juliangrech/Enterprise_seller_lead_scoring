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

text(34,24,'TASK 12',21,True,ACCENT)
text(34,54,'Seller lead scoring | Four EA layers',43,True)
text(35,111,'My weekly batch prediction system: lead data, model, database and monitoring',24,False,MUTED)

lane(155,'Business',['Who acts?'],'#e9f0f9',[
    ('Sales representatives',['Check the ranked leads.', 'Call up to 60 each week.','A person makes the final decision.'],'DECISION OWNER',True),
    ('Sales manager',['Manages the calling queue.','Checks the model and results.','Around 300 leads per week.'],'PROPOSED ROLE',True),
    ('Prioritisation policy', ['Score the leads each week.', 'Contact the highest-ranked', 'Leads first.'], 'BUSINESS RULE', True),
    ('Fallback process',['If scoring fails, retry or use.','Otherwise, call leads in','the order they arrived.'],'PROPOSED POLICY',True),
])
lane(372,'Data',['What is stored?'],'#e7f2ee',[
    ('Olist lead data',['8,000 leads and 842 deals.','Processed Parquet input.','Split using contact dates.'],'01  INPUT'),
    ('Model artefact',['Logistic regression (Joblib).','Test AUPRC: 0.1752.','Jan–Mar fit and Apr–May test.'],'01 / 02  MODEL'),
    ('Predictions table',['Batch ID, lead ID, score,','origin, version, timestamp.','338 rows in weekly run.'],'02  DATABASE'),
    ('Files and metrics',['CSV, JSONL and .prom files.','Historical metrics retained','by Prometheus.'],'02 / 03  STORAGE'),
])
lane(589,'Application',['Which software?'],'#f0eef8',[
    ('lead_scoring',['Training, feature extraction,','data validation and tests.','Shared preprocessing.'],'01  PACKAGE'),
    ('Batch scoring',['Ranks weekly leads.','338 leads in 0.111 s.','3,040 leads/s.'],'02 SCORER'),
    ('Metrics exporter',['Reads batch_metrics.prom.','Exposes metrics on port 9108.','Scraped every 5 seconds.'],'03 EXPORTER'),
    ('Grafana dashboard',['Count, batch duration,','throughput and distribution','of marketing origins.'],'03  DASHBOARD'),
])
lane(806,'Technology',['Where it runs?'],'#f8f0e4',[
    ('Local host',['Windows 11 / WSL2.','Ubuntu 24.04 and Python 3.12.','Git version control.'],'RUNTIME'),
    ('Batch container',['seller-leads:0.3.','On-demand Docker job.','Full weekly run: 3.312 s.'],'CONTAINER'),
    ('PostgreSQL 18',['Database service in Compose.','Persistent db_data volume.','Retains previous batches.'],'DATABASE HOST'),
    ('Monitoring stack',['Docker Compose services:','exporter, Prometheus, Grafana.','Separate persistent volumes.'],'INFRASTRUCTURE'),
])

text(38,1031,'SYSTEM FLOW',21,True,ACCENT)
text(38,1067,'01  Prepare: Load Olist data and train the model.',23,True)
text(38,1100,'02  Score: Rank leads and save results to PostgreSQL.',23)
text(990,1067,'03  Monitor: Prometheus collects data for Grafana.',22,True)
text(990,1100,'04  Decide: Sales representatives choose who to call.',23)
d.line((38,1141,1882,1141),fill='#d7e0e3',width=2)
d.rounded_rectangle((40,1158,65,1181),radius=4,fill=ACCENT)
text(75,1157,'Component / flow labels',18,False,MUTED)
dashed(380,1158,405,1181,'#8294a2')
text(416,1157,'Dashed is the proposed enterprise workflow, not deployed',18,False,MUTED)
text(38,1191,'Benchmark: 2–8 Apr 2018, scoring timer excludes database writes and container startup. Full run includes both.',20,False,MUTED)

output = Path(__file__).resolve().with_name('four_ea_layers.png')
im.save(output, dpi=(160,160))
print(f'Saved {output}')
