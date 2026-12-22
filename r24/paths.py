from pathlib import Path
W=Path(__file__).resolve().parent
A=W/'S1'
B=I=W/'S2'
O=W/'display'
R=A/'results'
U=B/'results'
V=W/'S3/results'
if __name__!='__main__':
 for p in [O/'Figures',W/'artwork',W/'checks']:p.mkdir(parents=True,exist_ok=True)
