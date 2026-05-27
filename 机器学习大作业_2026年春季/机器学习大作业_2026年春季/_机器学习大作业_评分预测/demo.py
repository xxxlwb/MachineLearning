import random

# str1 = ''
# with open('test_label.txt','r') as f:
# 	for line in f:
# 		a = line.split()
# 		str1 += '	'.join(a[:2]) + '\n'

# with open('test.txt','w') as f:
# 	f.write(str1)

str1 = ''
with open('movie_genres.txt','r') as f:
	for line in f:
		a = line.split('|')
		a.pop(1)
		a.pop(3)
		a.pop(4)
		str1 += '|'.join(a) + '\n'

with open('movie_genres2.txt','w') as f:
	f.write(str1)