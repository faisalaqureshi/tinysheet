import pickle,sys,base64,os
from tinysheet.net import save
save(pickle.load(open('m_all.pkl','rb')),'tinysheet/model.bin')
b=open('tinysheet/model.bin','rb').read()
open('web/model.js','w').write('// 8-bit weights, base64\nconst TINYSHEET_MODEL = "'+base64.b64encode(b).decode()+'";\n')
print('model.bin',len(b))
