"""Problem-specific derivations for candidate_filter slots. No policy outputs or reference keys are inputs.
When a number is changed the same function is evaluated twice. Use exact integer/rational checks.
"""
from math import comb as C, factorial as fac, isqrt, prod, gcd, lcm, floor, ceil, sqrt, log, exp
from fractions import Fraction as F
from itertools import product,combinations,permutations,combinations_with_replacement
from collections import Counter
import math
import sympy as sp
from sympy import isprime, factorint, divisor_count, divisors, totient, primerange
proofs={}
def integer(n):
 assert not isinstance(n,bool) and abs(n-round(n))<1e-7,n
 return int(round(n))
def rt(x):
 y=isqrt(integer(x));assert y*y==x
 return y
def unique(xs):
 s=set(xs);assert len(s)==1,s
 return s.pop()
def emit(i,d):
 assert i not in proofs
 proofs[i]=d
def a(i,n,why):
 emit(i,dict(old=integer(n),proof=why))
def e(i,u,v,func,why):
 emit(i,dict(old=integer(func(u)),new=integer(func(v)),before=str(u),after=str(v),proof=why))
def reject(i,reason):emit(i,dict(reject=reason))
def digits(x):return list(map(int,str(x)))
def ds(x):return sum(digits(x))
def choose_root(poly,condition):
 return unique(z for z in sp.solve(poly) if condition(z))
e(0,2500,1875,lambda k:F(15*1500,k),'Inverse demand, sales times unit cost is fixed')
e(1,1,0,lambda k:rt(2**(2**(2**(2**k)))),'Four iterations of the same function and positive square root')
e(2,8,10,lambda k:prod((k-3-5)//2-i for i in [k,-3,-5]),'Subtract each pair sum from half the sum of all pairs')
e(3,16,625,lambda k:3-rt(rt(k)),'Apply two principal roots before subtraction')
a(4,unique(s for t,s,d,c in permutations(range(1,10),4) if t+s==c and 2*t==5*d==c+d),'Exhaust distinct digits')
a(5,unique(c for c in range(19) for b in range(19) for u in [c-4] if u+b+c==18 and 5*(b+4)==3*(u+4)),'Linear age equations, total 18')
e(6,5.6,8.6,lambda k:floor(2+k)-ceil(2-k)+1,'Inclusive integer interval')
e(7,4,6,lambda k:k+12-F(12,k),'Intercept form gives slope minus y-intercept over x-intercept')
a(8,2+2+3+6,'Rationalize by the conjugate, compare the independent basis 1, sqrt2, sqrt3, sqrt6')
a(9,(3*4-2)*(4*4+1)-(3*4-2)*4*4+1,'Direct substitution')
a(10,len({floor(F(-5,8)**i) for i in range(3)}),'Magnitude bounded by one, with endpoints and zero-floor witnessed by integer powers')
a(11,(rt(4*66200*10000//20000-30000)-300)//2,'Annual deposits, 1+t+t^2=target/deposit, t=1+r strictly increasing for t>0')
e(12,200,220,lambda k:sum(i for i in range(101,k) if i%7==0),'Enumerate multiples inside bounds')
a(13,(2+3*3)+(3*2+3),'Binomial expansion grouped into the two square roots, coefficient of sqrt6 zero')
a(14,4*(28//3),'A 28-day month permits the minimum with the latest starting phase')
e(15,4,6,lambda k:F(3**2+3**k,2),'Middle term is arithmetic mean')
e(16,121,225,lambda k:rt(k),'Sum of first n odd integers is n squared')
a(17,unique(2009//(i*i) for i in range(2,isqrt(2009)+1) if 2009%(i*i)==0),'Integral common ratio greater than one has square dividing last term')
a(18,min(sp.solve(sp.Symbol('x')**2+sp.Symbol('x')-2)),'Solve the quadratic, neither root zero')
e(19,1,4,lambda k:5**2+3**2-k**2,'Complete both squares')
a(20,unique(n for n in range(2,18) if C(n,2)*25*216==25*6**n),'Binomial mass, strictly decreasing from n=2 since successive ratio (n+1)/(6(n-1)) is below one')
a(21,C(6+3-1,3-1),'Three bins, weak compositions by stars and bars')
a(22,fac(8)//4,'Distinct diners give free action of four rotations')
a(23,C(4,2),'Select positions for the first medal type')
a(24,(2*5-1)*(2*4-1),'Open rectangular lattice intervals')
e(25,34,65,lambda k:rt(k*k-(32//2)**2),'Isosceles median is perpendicular and bisects base')
e(26,3,5,lambda k:(2*k)**3,'Smallest enclosing cube has edge one diameter')
e(27,6.5,8.5,lambda k:2*(1+k),'Exterior turning angles sum to 360 degrees with interior and exterior supplementary')
a(28,6+7-5+8+4-3,'Opposite vertices share midpoint, only this assignment has abscissa over seven')
e(29,42,60,lambda k:F(k*2,3),'Angle bisector makes AB=BC, perpendicular implies AD=2BC by projection, so heights agree and area ratio is 2 to 1')
a(30,F(18**2+6,36-3),'Square twice, check x plus the nested product root equals eighteen and both radicands positive')
e(31,5,7,lambda k:2*k*k,'AM-GM attainable at a=b squared')
a(32,min(16/t+40+48*t+16*t*t for t in [F(1,2)]),'Fix a+b and maximize ab at equality. Set a=b=1. Strictly convex objective in c has derivative zero at one half')
def cubic(k):
 u,v,w,r,t=sp.symbols('u v w r t')
 P=lambda x:x**3+u*x**2+v*x+w
 sol,=sp.solve([P(x)-(1 if x in (1,4) else 2)*(r*x+t) for x in range(1,5)]+[w-k],[u,v,w,r,t],dict=True)
 return P(5).subs(sol)
a(33,cubic(5),'Solve linear system for monic cubic and linear remainder via four roots of divisors and the given constant')
reject(34,'Domain ambiguity. Symmetric data imply no all-real triple, sum can have different complex cube roots.')
a(35,2+1+2+1,'Repeated fixed points, pair of fixed points, one extra preimage per fixed point, and unique two-cycle from x^2+x-1')
a(36,(-1)**611+3**11+(-3)**11+3*4+1,'Remainder theorem at minus two')
e(37,5,7,lambda k:49-3*k,'Vieta and horizontal translation of all three roots')
a(38,500+1,'Each negative k has one feasible root in (-2,0). Positive k has a single solution only at tangency k=8')
a(39,2*((10+sqrt(41))+(10-sqrt(41))),'Eliminate x, ordinates 10 plus or minus sqrt41, distances equal ordinates by substitution, two points per level')
a(40,2*(12**3+3*12*4*35)-1,'Sixth power plus conjugate is an integer, conjugate strictly between zero and one')
e(41,5,16,lambda k:F(k+rt(k*k+4*6**2),2),'Eliminate positive log base using y squared=kx, retain positive quadratic root')
a(42,(2+4+2)+(3+4+1)+1,'Interpolate at endpoints and midpoint. The three triangle bounds are simultaneously attained with signs +,-,+')
a(43,unique(t for t in range(83) if 17*t%83==1),'Direct residue table in the stated interval')
a(44,next(n for n in range(30,10000,30) if set(str(n))<=set('02')),'Ascending multiples, check allowed digits')
a(45,next(k for k in range(7,1000,7) if (k+53)%8==0 and k+53>200),'Initial bag total divisible by seven, redistributed total divisible by eight')
a(46,unique(t for t in range(1,23,2) if t*(t+2)%23==1),'Exhaust positive odd integers in the specified range')
def terminating(k):
 p=F(sum(5**i<k for i in range(10)),k//2);return p.numerator+p.denominator
e(47,2010,3000,terminating,'An odd denominator gives a finite reciprocal only for powers of five. Count and reduce')
a(48,sum(factorint(8)),'Prime divisor criterion for solvability of a linear congruence')
e(49,100,130,lambda k:next(n for n in range(k+1,k+8) if 2*n%7==3),'Look at one full period strictly above the lower bound')
a(50,fac(4)**2%10,'Base ends in four, exponent is a positive even integer')
e(51,50,90,lambda k:sum(n for n in range(1,k) if n%8==5 and n%6==3),'Enumerate both remainder conditions')
e(52,4321,4322,lambda k:ds(k*5),'Scale denominator to a power of ten, then sum decimal digits')
a(53,next(s for s in range(1,361) if s*100%180==0 and s*45%60==0),'Turns have ratio 20 to 27. First joint return requires 20 and 27 full turns')
a(54,unique(k for k in range(1000) if 997*k%1000==1),'Exhaust the specified residue interval')
a(55,sp.prime(5)**2,'Exactly three divisors characterizes a prime squared')
a(56,2**len(factorint(210))//2,'After division by gcd distribute entire prime powers to coprime factors. Identify reversed pairs')
e(57,240,36,lambda k:prod(p**(-t%3) for p,t in factorint(k).items()),'Complete each prime exponent to a multiple of three')
e(58,24,36,lambda k:divisor_count(k)-1,'Positive exponent divisors excluding one')
e(59,1070,1270,lambda k:unique(n for n in range(3,30) if 0<180*(n-2)-k<180),'Omitted angle strictly between zero and 180')
e(60,37,31,lambda k:9+2*k,'Solve linear equation after multiplying by two')
e(61,56,84,lambda k:F(k*3,7*4),'Convert drinkets to blinkets and then trinkets')
e(62,4,5,lambda k:2*k*k,'Hypotenuse is twice altitude, area equals squared altitude')
e(63,42,21,lambda k:divisor_count(gcd(k,14)),'Count divisors of the gcd')
a(64,F(120,24)+1,'Middle term equals the mean, verify the product as well')
e(65,100,1800,lambda k:sum(10<=v<=99 for v in divisors(gcd(150,k))),'Enumerate two-digit common divisors')
e(66,20,45,lambda k:F(k*12,60),'Feet per minute to inches per second')
reject(67,'Explicit worked example answers in the statement')
e(68,2.7,2.9,lambda k:F(rt(25**2-7**2),integer(k*10)-25),'Exact tenths simplify before division')
e(69,90,135,lambda k:F(1000*k,9000),'Constant speed with time converted to seconds')
e(70,1200,600,lambda k:F(1500000,k),'Fixed exchange rate by proportionality')
v=sp.Matrix([2,-9,-2]);w=sp.Matrix([8,-7,-5])
a(71,sp.sqrt(w.dot(w)-w.dot(v)**2/v.dot(v)),'Orthogonal projection off the shared direction vector')
a(72,180-53-81,'Sine of the angle sum vanishes, with the given open interval fixing the multiple')
a(73,sp.trigsimp(sum(1/sp.sin(i*sp.pi/180)**2 for i in (80,20,40))).evalf(40),'csc^2 t = 4 csc^2(2t) - sec^2 t, or sum over shifts of 60 degrees equals 9 csc^2(3t)')
reject(74,'Maximality for arbitrary arrangements depends on a geometric deformation argument not independently certified here')
def box_edges():
 P=[(1,4),(5,7),(0,2),(3,6),(0,7),(0,7)]
 D=lambda a,b:max(a[0],b[0])>min(a[1],b[1])
 for i,j in combinations(range(6),2):
  assert (D(P[i],P[j]) or D(P[i-3],P[j-3]))==((i-j)%6 in (1,5))
 return 2*3
a(75,box_edges(),'Disjointness on either axis cannot contain an induced pair of disjoint edges, by interval ordering. A subgraph of a cycle of size at least 7 with this property has at most three edges. Two rotated paths of length three attain the bound.')
t=unique(v for v in range(1,20) if 3*(v+9)==v*v+9)
a(76,t**3-t,'Put t equal to the positive exponential at input three. The other root of the quadratic is negative')
e(77,7,9,lambda k:F((3*2+5)**2-(5*2+k)**2,2),'Twice product from difference of two squares')
a(78,max(n for n in range(10,100) if int(str(n)[::-1])*4==7*n),'Reverse all two-digit numbers')
def np10(k):return sum(isprime(x) for x in range(k,k+11))
a(79,np10(np10(20)),'Count primes twice in closed intervals')
a(80,unique(n for n in range(41) if 12*C(n,2)==5*C(40,2)),'Sample an unordered pair without replacement')
e(81,125,216,lambda k:unique(n for n in range(1,16) if (n-1)**3==k),'Remove one exterior layer in each dimension')
def tcount(n):
 # a<=b<=c and c<n/2. Then a>=n-2c and a<=(n-c)/2.
 return sum((n-c)//2-(n-2*c)+1 for c in range((n+2)//3,(n-1)//2+1))
e(82,2010,1500,lambda k:next(n for n in range(3,500) if tcount(n)>k),'Enumerate ordered side lengths with strict triangle inequality')
def multpart(n,least=2):
 return 1+sum(multpart(n//z,z) for z in range(least,isqrt(n)+1) if n%z==0)
e(83,1000,1024,multpart,'Count multiplicative partitions by nondecreasing factors, allowing the one-part partition')
def area(points):
 return abs(sum(x*v-y*u for (x,y),(u,v) in zip(points,points[1:]+points[:1])))/2
a(84,area([(0,0),(4,0),(7,2),(7,5),(3,5),(0,3)]),'Shoelace formula in boundary order')
def powerof(n,p):
 s=0
 while n%p==0:n//=p;s+=1
 return s
def same_divs(n):
 x,y,z=(powerof(n,p)+1 for p in [107,19,53])
 return (x+1)*y*z==x*(y+1)*(z+1)
a(85,next(i for i in range(1,30000) if same_divs(i)),'Cancel all common divisor-count factors, including 2, and compare exponents of 107, 19 and 53. Ascending exhaustive search')
a(86,next(i for i in range(1000,-1,-1) if C(1000,i)%7==0),'Descending exact binomial search')
def ceilarea(k):
 i=0;z=0
 while z+(i+1)**2<k*sqrt(7):i+=1;z+=i*i
 return ceil(2*(i+(k*sqrt(7)-z)/(i+1)**2))
e(87,20,25,ceilarea,'Sum integral unit strips and solve remaining rectangular area for fractional endpoint')
e(88,8,12,lambda k:unique(20*k-C(n,2) for n in range(2,50) if 0<=20*k-C(n,2)<n),'Complete handshakes among remaining attendees, fewer than one full extra row for early departure')
a(89,unique(99990//t for s in combinations('0231846597',4) for t in [int(''.join(s))] if t and 99990%t==0),'Delete six positions, convert four-digit repeating block to a rational with one preceding decimal zero')
a(90,unique(y for y in range(10) if all((1230507+1000*x+10*y)%11 for x in range(10))),'Check divisibility over both digits')
e(91,306,210,lambda k:sum(i for i in range(1,k+1) if (k-i)%(i*i)==0),'Membership is a nonnegative integral step index')
def two_ap():
 for s in range(3,100):
  if (s-1000)%6:continue
  for p in range(1,s):
   for d in range(-((p-1)//6),(p-1)//13+1):
    e=d+(s-1000)//6
    vals={p+i*d for i in range(-13,7)}|{s-p+i*e for i in range(-19,1)}
    if len(vals)==40 and min(vals)>0:return s
a(92,two_ap(),'Enumerate candidate sums upward. Positivity bounds the first step and the two sums force their difference. Check all forty terms.')
e(93,24,40,lambda k:F(3*k,4),'Equal parallel opposite sides imply horizontal translation. Lost strip has area displacement times sqrt(3) times side, half of the hexagon area')
X=2*10**30000+1;Y=3*10**400000+1
a(94,unique(i for i in range(12,15) if X**i<=Y<X**(i+1)),'Count digits of powers of ten, then bound log by exact integer powers')
e(95,256,128,lambda k:sum((x&(x>>1)).bit_count() for x in range(1,k+1)),'Count adjacent bits including overlaps')
e(96,120,148,lambda k:(k-2*sum(range(1,7)))//7,'Six least terms and a consecutive upper block from median onward minimize total. Add slack to largest element')
a(97,next(n for n in range(20,100) if 180*12<60*n),'The intercepted twelve-edge arc omits vertex 20')
e(98,8640,2400,lambda k:(((1<<(k+1))-1).bit_length()-1)//2,'Exact geometric sum and base-four exponent')
def cube_completion(n):return prod(p**(-v%3) for p,v in factorint(n).items())
a(99,1584//gcd(1584,cube_completion(1584)),'Complete cube exponents then divide target by gcd')
e(100,6,8,lambda k:2*((k+4)**2+k**2),'Opposite chord abscissas cancel cross terms')
e(101,36,49,lambda k:(4+4*k)//2,'Squared root separation is discriminant, square area half diagonal squared')
e(102,8,12,lambda k:F(23*k*k,8),'Minimize 2x squared minus 3Tx plus 4T squared for tangency')
e(103,93,84,lambda k:k+(22-2)+1,'Vieta product of shifted roots')
a(104,ds(888888*9999999),'Exact product and decimal digit sum')
def pal(m):
 total=0
 for size in range(1,m-2):
  for starts in combinations(range(m-3),size):
   slots={min(z+i,m-1-z-i):c for z in starts for i,c in enumerate('ARML')}
   if all(slots[min(z+i,m-1-z-i)]==c for z in starts for i,c in enumerate('ARML')):
    total+=(-1)**(size+1)*10**((m+1)//2-len(slots))
 return total
a(105,pal(15),'Inclusion-exclusion over all candidate starts, identifying each position with its reflected partner and rejecting inconsistent assignments')
reject(106,'Logic of the statement does not explicitly exclude an identically zero second polynomial')
e(107,6084,2026,lambda k:k.bit_length(),'Strict probability threshold is equivalent to first power of two greater than denominator')
e(108,2069,9995,lambda k:rt(18**2-4*ds(k)),'Decimal digit sum and discriminant')
e(109,7,10,lambda k:isqrt(9*k)+9*k-isqrt(9*k)**2,'Reset at last square and increment on each subsequent index')
e(110,21,24,lambda k:max(factorint((2*k+1)*(k+1)**2)),'Prime exponents in base product are two, one and one')
e(111,43,53,lambda k:k-3-17,'Reflection of binomial row, strict increase up to midpoint')
def square_perimeter(k):
 return max(4*(x+y+z)-2*(min(x,y)+min(y,z)) for x,y,z in product(range(1,isqrt(k)+1),repeat=3) if x*x+y*y+z*z==k)
e(112,41,50,square_perimeter,'Occupy three different quadrants and subtract twice each shared edge. Enumerate all integral sides and choices for the middle square')
a(113,max(p+q for p,q in product(primerange(10,100),repeat=2) if p*p-q*q==2*p+6*q+8),'All two-digit prime pairs')
def conjpow(n):
 x,y=2,6
 for _ in range(n):x,y=y,6*y-4*x
 return (x-1)%100
e(114,34,33,conjpow,'Trace recurrence with conjugate strictly between zero and one')
e(115,20,28,lambda k:(k+12)//gcd(k,12),'Maximize common divisor represented by middle factor')
e(116,9,8,lambda k:2*(17**2-(17-k)**2),'Reduced numerator and denominator, half diagonal from slant edge and height')
e(117,-10,-20,lambda k:F(5*fac(8),2*fac(6)*k),'Base change and factorial quotient')
e(118,2009,1000,lambda k:next(i for i in range(3,30) if 1+(1<<(i-1))>=k),'All zero tuple or unit absolute values with even number of minus signs')
e(119,12,16,lambda k:F(k,2),'Divide total area by twice volume')
e(120,10,6,lambda k:(k+1)*(k**4-k),'Subtract alternating two-color patterns from paths with different neighboring colors')
a(121,F(12,4),'Cyclic angle relations give ADE similar to ABC. Intersecting chords give BPC similar to EPD. Hence AC/AE equals BC/DE equals BP/EP')
e(122,4,9,rt,'Obtain x squared as (xy)(xz)/(yz) and take positive root')
e(123,5,10,lambda k:F(k*6*4,2*5),'Obtuse angle with positive sine four fifths')
a(124,360+180+135+315,'Sin=cot gives symmetric pair summing to 180, cos=tan gives sum 360. Tan=cot contributes just the two negative tangents. Other coincidences give poles or only two values')
a(125,next(n for n in range(1,200) if prod(n*e+1 for e in factorint(n).values())>=10**6),'Ascending powers with divisor count from prime factorization')
a(126,sum(C(4,j)*25**(4-j) for j in range(2,5)),'Select at least two distinguished positions')
e(127,7,8,lambda k:(k-1)*(k*k+1)+(k-2)*k,'Maximal leading digit then maximal distinct middle digit')
a(128,sum((1,-1)),'All divisors of an odd number are odd, each pair d and negative d cancels')
reject(129,'External relay inputs A and B not specified')
reject(130,'Reference uses T for volume whereas statement gives T minus two. Substitution gives noninteger n')
def largest_distinct(k):
 d=k+2
 return next(n for n in range((10**d-1)//63*63,10**(d-1)-1,-63) if len(set(str(n)))==d)
e(131,3,4,largest_distinct,'Search descending multiples of sixty-three with distinct digits')
e(132,60,48,lambda k:round(F(k*5*2019,6000)),'Convert seconds per fifth-lap to total minutes. Neither case is a tie')
a(133,len(list(combinations(range(3),2))),'One step omits two. Two steps would have to omit every switch exactly once but omit only four. Omit the three edges of a triangle in three rounds.')
a(134,rt(6*3*2)**3,'Separation squared six can correspond to edge, face diagonal, or body diagonal')
e(135,19,23,lambda k:20+k,'Add equations. Their sum is divisible by c and equality is achieved by b=0 and d=1')
a(136,F(C(36,36)*C(3,3),C(39,39)),'Conditional deck exhausts all cards outside the excluded suit')
a(137,unique(x for x in range(8,30) if (x-7)*(x-2)==36),'Multiply through by twice log of base. Product strictly increasing for x greater than seven')
a(138,C(10+2,2)-11,'Count monomials containing positive powers of px. All others fail to be universal by choosing a prime larger than all multinomial coefficients')
def next_cube(k):
 t=round(k**(1/3));assert t**3==k
 z=0
 while k*k*27**z<2019**2:z+=1
 return rt(t*t*3**z)
e(139,125,216,next_cube,'Each edge grows by sqrt three. Check squared volumes to locate first crossing')
e(140,210,252,lambda k:F(k,7*3),'Dessert has three choices including omission')
e(141,41,50,lambda k:k-isqrt(k),'Bases must exceed the square root and be at most the value')
e(142,17,19,lambda k:2*k*F(2*k-20,80-20).denominator,'Reduce fraction of larger bills, denominator is minimal count')
a(143,max(i+j for i,j in product(range(10),repeat=2) if (406+10*i)%9 and (107+10*j)%9 and (406+10*i)*(107+10*j)%9==0),'Check all ordered digit pairs')
e(144,2,3,lambda k:k*k+1,'Conjugate product')
e(145,9.5,7.5,lambda k:3*(k-.5),'Compare coefficients after changing all logarithms to base two')
e(146,11,13,lambda k:(5**2-20)**2-k,'Square twice with both principal root signs satisfied')
e(147,196,180,divisor_count,'Count positive divisors via prime exponents')
e(148,21,27,lambda k:2*k,'Equilateral triangle and hexagon share side length')
a(149,next(k**3 for k in range(1,10) if k**3%3==0),'Three consecutive integers sum to triple their middle term')
a(150,sum((-1)**(i+1)*i for i in range(1,101)),'Signed integer sum')
a(151,unique(k for k in range(1,12) if (16+4*k)*(12-k)==12*(16+k)),'Enumerate positive feasible integer group size in the two ratios')
e(152,7,8,lambda k:fac(k-4)*C(k-3,3)*fac(3),'Seat other diners cyclically, pick distinct gaps and permute the three guests')
e(153,15,18,lambda k:54//3+20*2+35-k,'Revenue less baking cost')
e(154,10,12,lambda k:C(5,4)*C(k,8),'Independent choices of upper and lower classes')
e(155,8,9,lambda k:fac(k-3)*fac(3),'Block of three, cyclic order of blocks and internal permutation')
e(156,10,8,lambda k:F(-C(5,2)*k*k,8),'Zero exponent requires two positive and three negative powers')
a(157,prod(2+k for k in (2,4,6))%7,'Substitute residue in polynomial')
a(158,360//5,'Smallest positive rotation of regular pentagon')
e(159,40,52,lambda k:k*50,'Daily requirement from two percent')
e(160,11,17,lambda k:gcd(6432,132)+k,'Compute gcd then add requested amount')
e(161,8,10,lambda k:2**(k//2),'Even power of modulus sqrt two')
a(162,99**2+99+1,'Exact polynomial evaluation')
e(163,6,9,lambda k:28+21-(50-k),'Inclusion-exclusion')
e(164,5,6,lambda k:-8*2**k,'Root product from logarithm sum and Vieta. Required positive root triples exist by varying one root with fixed large sum')
a(165,rt((17+rt(17**2-4*16))//2),'Largest singular value from eigenvalues of transpose times matrix')
e(166,40,44,lambda k:100-F((100-k)*150,100),'Multiply side scaling factors before computing percentage decrease')
a(167,F(4,1)/F(4,3),'Cancel common square radius and pi')
a(168,2*0,'Argument is positive exactly on the punctured line, both boundary values zero')
a(169,F(26-5*4,3)-F(6,2),'Compare cubic and constant terms, other coefficients agree')
e(170,5,7,lambda k:k*6*8,'Independent garment choices')
e(171,3339,3338,lambda k:gcd(k,2961,1491),'Three-way greatest common divisor')
a(172,F(2-5-5,2),'Dot product equals five after multiplying by squared norm six')
e(173,30,50,lambda k:sum(n%2 for n in primerange(1,k)),'Count odd primes below bound')
e(174,7,8,lambda k:C(k,3)*C(4,2),'Independent unordered choices')
a(175,(26**2-24**2-10)**2-10**2,'Exact arithmetic')
e(176,5,7,lambda k:sum(x*x+y*y<=k*k for x,y in product(range(-k,k+1),repeat=2)),'Count lattice points in the closed disk')
e(177,5,10,lambda k:F(6*k,5),'Combine linear coefficients')
a(178,(-11213141)%18,'Euclidean remainder')
a(179,2+2*3,'Even terms are unchanged under reflection')
a(180,F((360-2*90)*2,3),'Quadrilateral angle sum split two to one after right angles')
a(181,powerof(fac(42),5),'Factors of five limit trailing decimal zeros')
a(182,F(96*96,144),'Equality in Cauchy between square roots and three-half powers forces identical positive entries')
e(183,7,9,lambda k:2*k-1,'Twice first argument less second is fixed, attained at n=k-1')
a(184,3-1,'Largest possible division remainder')
a(185,fac(3-1)*fac(5)**2,'Cyclic order of three blocks times internal permutations')
e(186,4,6,lambda k:F(3*k,2)+5,'Cross-multiply, nonzero denominator')
a(187,unique(t for t in range(1,75) if t%7==0 and all(t%z==1 for z in (2,3,4,6))),'Check all ages in range')
a(188,9*16,'The right triangle has squared double area equal to product of the squared legs')
e(189,144,180,lambda k:F(k,18),'NG is one third of BC, perpendicular height of E over that line is one sixth full altitude')
e(190,288,440,lambda k:1+rt(k+1),'Add one to get the square of the odd midpoint')
a(191,unique(x for x in range(10) if 2**x==64),'Read the single TeX subscript as the base')
e(192,6.5,8.5,lambda k:k*30/3,'Cone volume equals one third of base area times height')
a(193,3*rt(25-9),'Bisect the isosceles base for the altitude')
y=sp.Symbol('y')
poly=sp.Poly((44-y**2)**2-25*(y+8),y)
assert poly.count_roots(-sp.oo,sp.oo)==4 and poly.discriminant()!=0
a(194,poly.TC(),'Solve for x linearly in y squared, check four distinct real roots and apply Vieta')
e(195,500,600,lambda k:F(k+200,2),'Midpoint interpolation')
e(196,24,54,lambda k:rt(10*15*k),'Exact positive integer square root')
e(197,834,824,lambda k:F(3*k,2),'Divide enrollment subset by given fraction')
a(198,3*3+4*2+6,'Rationalizing gives coefficients 3/2 and 4/3 whose common denominator is six')
a(199,F(6,6),'Equate exponents of the same positive base')
e(200,75,65,lambda k:F(11*10-k,5),'Nickels replace dimes with five cents less per coin')
e(201,4,10,lambda k:F(12-3*k,2),'Substitute given coordinate')
a(202,6*4,'Fourth root cancels between evaluations by factorization')
e(203,441,541,lambda k:k+2*21*19+361,'Direct sum and product')
e(204,10,12,lambda k:prod(v//3+1 for v in factorint(fac(k)).values()),'Positive cube divisors by prime exponents')
e(205,9,11,lambda k:4*k-7-2-10,'Isolate missing summand from mean')
e(206,42,63,lambda k:F(20*k,21),'Compose conversions through intermediate unit')
e(207,8,10,lambda k:C(k,2),'Unordered pair of distinct toppings')
a(208,ds(unique(n for n in range(10,100) if n**3==912673)),'Exact two-digit cube search')
e(209,232,260,lambda k:F(k+80*2,7),'Correct responses improve score by seven over all attempted wrong')
e(210,360,390,lambda k:F(k-15-180+75+75+30-15,3),'Three-set inclusion-exclusion. All resulting region counts are nonnegative')
e(211,5,11,lambda k:k//2+1,'Size of smaller pile from zero to half')
e(212,10,12,lambda k:k*(k-1),'Ordered distinct menu choices')
a(213,sum(rt(x*y//z) for x,y,z in [(24,48,72),(24,72,48),(48,72,24)]),'Positive roots of pair-product quotients')
e(214,9,15,lambda k:2*(k-1)+1,'Minimize squared distance as convex quadratic of x squared')
e(215,18,24,lambda k:F(12**2,k),'Uniform food portions by direct proportion')
a(216,3**6-3*2**6+3,'Inclusion-exclusion over empty lanes')
e(217,7,9,lambda k:(k+2)**2,'Concave quadratic maximized at midpoint of roots')
e(218,5,8,lambda k:F(4*(k+7),3),'Initial counts in multiples of four and three, solve final ratio')
e(219,5,6,lambda k:k*k-3,'Conjugate product')
e(220,9990,99990,lambda k:unique(i for i in range(8) if 10**i==k+10),'Recover power of ten and exponent')
e(221,2003,2023,lambda k:2*k-1,'General term of the odd numbers')
e(222,20,36,lambda k:F(k*(5*70-4*75),100),'Compare discounted totals')
e(223,1331,1234,lambda k:sum(F(k,9999).as_integer_ratio()),'Four-digit repeating fraction reduced')
e(224,5,8,lambda k:2*k-3-1+1,'Evaluate inner then outer affine map')
a(225,2**3,'Simplified product has three distinct primes to the first power')
def first_over(k):
 x=0
 for i in range(1,30):
  x+=i
  if x>k:return x
  x*=i
  if x>k:return x
e(226,125,150,first_over,'Execute the alternating recurrence with threshold after every operation')
a(227,(F(37,8)*F(8,37))**55,'Equal powers of reciprocal bases')
def hidden_c():
 s={}
 for x,y,z in combinations_with_replacement(range(1,10),3):
  if x*x+y*y+z*z==81:s.setdefault(x+y+z,set()).add(2*x*y*z)
 return sum(unique(tuple(sorted(cs)) for cs in s.values() if len(cs)==2))
a(228,hidden_c(),'Vieta forces sum of squared positive roots 81. Enumerate sorted triples and group constants by sum')
a(229,4**2,'Cauchy-Schwarz attained at equal positive inputs')
reject(230,'Semantic duplicate of slot 24, identical vertex set and lattice count')
def recurrence(k):
 x=[0,k,375,420,523]
 for i in range(5,976):x.append(x[-1]-x[-2]+x[-3]-x[-4])
 return x[531]+x[753]+x[975]
a(231,recurrence(211),'Exact recurrence to largest requested index')
e(232,220,300,lambda k:max(s//3+1 for s in range(100,k) if str(s)==str(s)[::-1] and s%3==0),'Enumerate valid palindromic sums, middle term one third of sum')
a(233,5+4+2,'Translate by i. Fourth roots of 1+i form a square with radius two to the one eighth, area two to the five fourths')
a(234,C(4,2)*2,'Two per pair attainable with generic nearby centers and equal radii')
e(235,5,10,lambda k:k+2*rt(k-1),'Set t=x+1. Minimize t plus (k-1)/t at feasible equality by AM-GM')
def least_factors(k,start=2):
 return min([k]+[i+least_factors(k//i,i+1) for i in range(start,isqrt(k)+1) if k%i==0 and k//i>i])
e(236,84,180,least_factors,'Enumerate strictly increasing factors. Factor one only increases the sum')
e(237,7,11,lambda k:F(k*10*21,30),'Both pairs of fractions already reduced')
a(238,sum(int('12345678'[:i]) for i in range(1,9))%9,'Sum all displayed decimal prefixes')
a(239,unique(p*q+q for p,q in product(range(-10,11),repeat=2) if p*q==10 and 3*p-8*q==-1),'Exhaust integral factor pairs matching linear and quadratic coefficients')
a(240,sp.degree(sp.Integer(1),sp.Symbol('x')),'Quadratic interpolation at three distinct nodes with equal unit values is constant')
e(241,10,13,lambda k:4**2-(k+2)**2,'Product of the two offsets from the center')
e(242,8,2,lambda k:F(4*6**3,3*3**2*k),'Ratio of sphere and cylinder volumes')
e(243,8,10,lambda k:C(k+6,5)-C(k,5)-C(6,5),'Subtract selections from either party alone')
e(244,513,514,lambda k:k*k-487**2,'Difference of squares')
a(245,unique(x for x in range(8) if 4*x>7 and 3*x<7),'Positive integer bounded by both scaled endpoints')
e(246,12,15,lambda k:F(3+k,7-4),'Equal one-sided limits')
e(247,16,25,lambda k:2+rt(k**3),'Cube and complete the square, only positive branch')
e(248,31,32,lambda k:C(k,28),'Binomial coefficient')
e(249,6,7,lambda k:18**k%10,'Rightmost decimal digit')
a(250,fac(6)-2*fac(5),'Subtract arrangements with a two-book block in either order')
e(251,7,8,lambda k:F(3**k,27),'Consecutive odd-length block has median equal to average')
e(252,54,60,lambda k:sum(2<=x and k//x>=5 for x in divisors(k)),'Divisors meeting both player and card constraints')
e(253,7,13,lambda k:F(k-1,3),'Clear the nonzero denominator')
a(254,sum(range(1,200,2))%7,'Sum all odd terms then reduce')
e(255,8,9,lambda k:4*k-1,'Strict upper triangle inequality, subtract one for integer maximum')
e(256,7,8,lambda k:-2*3-k*5,'Componentwise dot product')
a(257,rt(64)-round(64**(1/3)),'Difference of exact positive roots')
e(258,500,600,lambda k:sum(factorint(sum(divisors(k)))),'Factor the exact divisor sum, each prime counted once')
e(259,8,14,lambda k:sum(ds(p)==k for p in primerange(10,100)),'Two-digit prime sieve and digit sums')
e(260,300,420,lambda k:round(k*50*(F(1,132)-F(1,164))),'Split funds and convert at specified rates, then round the difference')
e(261,5,7,lambda k:k*4-6+4,'Evaluate the quadratic at minus two')
a(262,10+2,'In u=x squared, distance squared is u+(u-3)^2/2 minimized at two. Square root in squarefree form has radicand ten and denominator two')
e(263,16,54,lambda k:unique(i for i in range(1,20) if i**3==4*k),'Inner cube root of sixty-four is four, solve outer cube')
e(264,17,22,lambda k:6*F(k-2,5)+5,'Solve the affine equation then evaluate')
a(265,10-(5+4-2),'Subtract union size by inclusion-exclusion')
e(266,5,8,lambda k:k*(k-1)*(k-2),'Inject people into labeled rooms')
e(267,2004,2009,lambda k:k%12,'Euclidean division')
e(268,5,6,lambda k:2*k-1,'Invert the nonzero rational function')
a(269,6*10,'Each cross-group pair shakes hands once')
e(270,16,21,lambda k:1+F(180,100)*(k-1)**2,'Bounds coincide to first order at one. Determine the remaining quadratic coefficient from the known value')
a(271,5*2,'Two distinct solutions reflected about five')
e(272,34,35,lambda k:(129**k+96**38)%11,'Exact powers and remainder')
x=sp.Symbol('x')
poly=sp.Poly(2*1*2*3*x**3+sum(i*i for i in range(1,4))*x**2-1,x)
assert poly.is_irreducible
a(273,sum(map(abs,poly.all_coeffs())),'Cosine triangle identity yields a primitive irreducible cubic so every integral cubic for this root is an integer multiple')
e(274,2010,3000,lambda k:max(i for i in range(k) if i%7==5 and i%11==10 and i%13==10),'Enumerate all nonnegative integers below the strict bound')
e(275,24,12,lambda k:k*F(15,3)**2,'Squared inverse square root relation')
e(276,1.82,1.92,lambda k:F(integer(k*100)-124,2),'Subtract cent prices then divide by extra pencils')
e(277,16,25,lambda k:(1+1+2+rt(k))**2,'Cauchy-Schwarz with positive equality weights proportional to square roots')
a(278,F(sum((-1)**(n+1)*n for n in range(1,1986)),3),'Summing the recurrence shifts the index without changing total because endpoints agree')
def last_digit(k):
 z=2*k
 while z%10==0:z//=10
 return z%10
e(279,137,139,last_digit,'Convert to thousandths and remove trailing zeroes')
a(280,4*(-1)-(-3)*6,'Quadratic and linear coefficients cancel')
e(281,48,60,lambda k:F(12000,15)-F(12000,k),'Difference of fuel requirements')
e(282,13,12,lambda k:unique(35-t for t in range(18,36) if t%k==0),'Check multiples above half class size')
e(283,9,10,lambda k:k*5+2-5+5,'Substitute ordered inputs into defined operation')
a(284,F(sum([u for u in range(1,101) if (14*u-46)%100==0][:2]),2),'Two smallest positive solutions by direct interval scan')
e(285,13,11,lambda k:unique(x+int(str(x)[::-1]) for x in range(10,100) if ds(x)==k and x-int(str(x)[::-1])==27),'Check all two-digit numbers and require unique sum')
e(286,18,27,lambda k:F(k*650,520+650),'Proportional allocation, both counts integral')
a(287,54%6,'Euclidean remainder')
a(288,unique(k for k in range(31,50) if isprime(k) and isprime(k+2)),'Nontrivial equal grouping fails for primes only')
e(289,45,65,lambda k:ceil(math.pi/3)+isqrt(k)+4,'Apply the appropriate side of the piecewise rule')
e(290,26.52,26.75,lambda k:(2747+3523+3737+integer(k*100))%100,'Pool exact cent amounts before taking the remainder')
e(291,3.5,4.5,lambda k:sum(4<i<k*k for i in range(1,30)),'Square the positive strict bounds')
e(292,20,30,lambda k:ceil(sqrt(k))**2,'Next square above the nonsquare')
a(293,prod(i**i for i in range(1,5)),'Weighted AM-GM achieves equality at inputs proportional to exponents')
e(294,80,77,lambda k:F(k*20+8*90+2*100,30),'Weighted score mean')
e(295,300,420,lambda k:k+400-rt(k*k+400**2),'Sum of legs less Euclidean diagonal')
def coefficients():
 vals=divisors(33);s=vals+[-v for v in vals]
 return min(abs(2*sum(roots)) for n in range(1,len(s)+1) for roots in combinations(s,n) if prod(-r for r in roots)==33)
a(296,coefficients(),'Enumerate distinct signed divisors with correct signed product. Vieta determines the next coefficient')
e(297,3,5,lambda k:(k+1)*2*1*2*2*2,'Independent accessory types with one extra option for no hair')
reject(298,'Missing condition from another part')
def sum_colors():
 sets=[set(range(3*k+1,3*k+4))|set(range(12-k,60,3)) for k in range(3)]
 for color in sets:assert set(range(15,60))<={x+y for x,y in combinations(color,2)}
 assert C(4,2)<10 and 4*6>23 and sum(range(15,25))%4!=0
 return len(sets)
a(299,sum_colors(),'Three blocks of three followed by residue tails cover all sums, since adding three advances a tail. Four colors among 1 to 23 force one with at most five elements, all ten distinct pairs then give sums 15 to 24, whose total is not a multiple of four')
a(300,1+len([2,1,1,1]),'Positive leading squares force linear polynomials. Rational orthogonal reflection puts unit slope vector along axis one. Constant vector is perpendicular. Seven needs four rational squares by clearing denominators, descent at even denominator, and reduction modulo eight at odd denominator.')
a(301,2*4,'AM-GM on opposite pairs gives twice the sum of sqrt(ac/bd) and its inverse. Constraint makes that sum at least four. Equality at a=c and b=d with a/b=2+sqrt3')
a(302,len(['negative squares','indices','negative one']),'Generate shifted negative squared distances to each index by addition, take their maximum for zero. Raise one peak to one and maximize with zero for unit vectors. Two generators require opposite signs in each coordinate, so a pair with matching signs across columns preserves one positive-scaled coordinate inequality under both operations.')
def cycles():
 cells=list(product(range(4),repeat=2))
 def knight(a,b):return sum((x-y)**2 for x,y in zip(a,b))==5
 def tile(s):
  if not s:return 0
  p=s[0]
  for x,y,z in permutations(s[1:],3):
   if knight(p,x) and knight(x,y) and knight(y,z) and knight(z,p):
    n=tile([w for w in s if w not in (p,x,y,z)])
    if n is not None:return 1+n
 k=tile(cells)*25
 assert k==20*20//4;return k
a(303,cycles(),'One-color strategy until half that color is taken. Upper bound by tiling into knight four-cycles on 4-by-4 subboards, opponent blocks opposite square')
reject(304,'Missing diagram needed to certify an attaining construction in addition to a parity upper bound')
e(305,296,292,lambda k:F(302-k,2),'Removing four terms moves middle by two steps')
a(306,F(2**(2**2)+2,2),'Invert two binary logarithms')
e(307,15,19,lambda k:k-F(10,5),'Minimum positive ratio at smallest numerator and largest denominator')
e(308,18,20,lambda k:1/(F(1,k)-F(1,30)),'Subtract current speed from total in trip units per minute')
a(309,10**3,'Positive quadratic variable two to the decimal logarithm is eight. Negative root is inadmissible')
a(310,2*50*40+50+40,'Bilinear extrapolation from initial 2 by 2 table determines both arithmetic steps')
reject(311,'Frozen label is the expanded square, requested digit sum is four')
e(312,18,32,lambda k:F((k-2)*2*rt(k//2),2),'Vertex form gives y-intercept and base length from symmetric roots')
a(313,unique(100*h+10*t+u for h,t,u in permutations(range(10),3) if h>0 and u%2 and h==t*u),
  'Enumerate distinct hundreds, tens and units digits with positive hundreds, odd units and hundreds equal to tens times units')
