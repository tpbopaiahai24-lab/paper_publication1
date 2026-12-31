"""Study 8, second pass: which whole-number counts fit every percentage that a paper reports? Each line: study, number of solutions,
(total, cancers, benign, cancers detected, benign cleared). A count is used only when the total is stated and one solution fits."""
# reconstruct counts from reported percentages: find (cancers, benign) pairs consistent with every reported rounded value
from itertools import product
def dec(x): return len(x.split('.')[1]) if '.' in x else 0
def ok(k,n,x): 
    d=dec(x); v=float(x); return any(abs(f(k/n)-v)<1e-9 for f in (lambda z:round(z,d),)) or abs(k/n-v)<=0.5*10**-d+1e-9
def fit(n,x): return [k for k in range(n+1) if ok(k,n,x)]
def fits(x):
    from functools import lru_cache
    return {n:fit(n,x) for n in range(1,1001)} if x else None
def solve(N,sens,spec,acc=None,ppv=None,extra=()):
    N=list(N) if hasattr(N,'__iter__') else [N]; S=fits(sens); B=fits(spec); E=[(fits(a),fits(b)) for a,b in extra]; out=[]
    for tot in N:
        for m in range(3,tot-2):
            b=tot-m
            if not S[m] or (B and not B[b]) or any((x and not x[m]) or (y and not y[b]) for x,y in E): continue
            for a in S[m]:
                for c in (B[b] if B else [None]):
                    if acc and c is not None and not ok(a+c,tot,acc): continue
                    if ppv and c is not None and not ok(a,a+b-c,ppv): continue
                    out.append((tot,m,b,a,c))
    return out
P=lambda n,r: print(n,len(r),r[:8])
P('Liu 40740878',solve(28,'0.789','1.000',extra=[('0.632','0.889'),('0.579','1.000'),('0.474','1.000'),('0.737','0.667'),('0.368','1.000')]))
P('Hao 39851945',solve(30,'0.765',None,extra=[('0.529','0.692'),('0.529','0.846'),('0.412','0.769')]))
P('Yang 42947077',solve(146,'0.902','0.776','0.829'))
P('Zhang 40950304',solve(45,'0.833','0.667','0.800'))
P('Yang 42528422',solve(351,'0.422','0.970','0.781'))
P('Iima 39565222',solve(range(40,334),'0.859','0.814',extra=[('0.988','0.721')]))
P('Sun 40100034',solve(48,'0.929','0.917','0.859'))
P('Ismail 41820213 (n=45, 25 cancers stated)',solve(range(20,46),'0.889','0.909','0.900',extra=[('0.778','0.818'),('0.667','0.727')]))
P('Luo 41345985 (243)',solve(243,'0.807','0.841','0.825'))
P('Guo 41566994',solve(110,'0.821','0.815'))
# Wang external: 161 cancers, 60 benign, specificity .883, PPV .934
print('Wang',[(tp,tp/161) for tp in range(162) if ok(tp,tp+7,'0.934')], 53/60)
P('Nie 42756326',solve(121,'0.806','0.878','0.860'))
P('Woudneh',solve(170,'0.921','0.972','0.953'))
P('Zhang 42052813 ext',solve(133,'0.952','0.929','0.940'))
P('Matsuda',solve(43,'0.821','0.867','0.837'))
P('Yurtseven',solve(80,'0.80','0.81','0.81'))
P('Fusco 153',solve(153,'0.970',None,'0.911'))
P('Wang 39996101 (137)',solve(137,'0.565','0.9267','0.8099'))
P('Galati 184',solve(184,'0.39','0.75','0.60'))
# fourth reading: total not stated; the smallest set that fits every percentage is used
def smallest(name,sens,spec,limit,top):
    """sens, spec: every percentage reported on the cancers and on the benign cases of one test set"""
    f=lambda n,x: any(ok(k,n,x) for k in range(n+1)); m=[n for n in range(3,top) if all(f(n,x) for x in sens)]; b=[n for n in range(3,top) if all(f(n,x) for x in spec)]
    r=sorted(((i,j) for i in m for j in b if i+j<=limit),key=sum); print(name,len(r),r[:6])
smallest('Zhi 40554435',('0.8936','0.8085'),('0.9252','0.9159'),1026,250)
smallest('Iima 39565222',('0.859','0.988'),('0.814','0.721'),334,234)
smallest('Sharma 42926176',('0.9086',),('0.9851',),3256,400)   # accuracy and both precisions then leave 186 and 336
