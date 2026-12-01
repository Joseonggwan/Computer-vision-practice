import os
os.environ['KERAS_BACKEND']='torch'	# tensorflow 없이 keras 사용
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from keras.datasets import mnist
import matplotlib.pyplot as plt

torch.manual_seed(0)

(x_train,y_train),(x_test,y_test)=mnist.load_data()	# MNIST를 읽고 [0,1] 텐서로 변환
x_train=torch.tensor(x_train,dtype=torch.float32).unsqueeze(1)/255.
x_test=torch.tensor(x_test,dtype=torch.float32).unsqueeze(1)/255.
loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_train),batch_size=128,shuffle=True)

zdim=2		# 잠복 공간의 차원 (2차원이라 그림으로 바로 확인 가능)

class AutoEncoder(nn.Module):
    def __init__(self,variational):
        super().__init__()
        self.variational=variational	# False: 오토인코더, True: VAE
        self.encoder=nn.Sequential(nn.Flatten(),nn.Linear(784,512),nn.ReLU(),nn.Linear(512,256),nn.ReLU())
        self.fc_mu=nn.Linear(256,zdim)		# 오토인코더는 z, VAE는 평균 mu
        self.fc_logvar=nn.Linear(256,zdim)	# VAE만 사용: 분산의 로그 log(sigma^2)
        self.decoder=nn.Sequential(nn.Linear(zdim,256),nn.ReLU(),nn.Linear(256,512),nn.ReLU(),nn.Linear(512,784),nn.Sigmoid())

    def encode(self,x):
        h=self.encoder(x)
        return self.fc_mu(h),self.fc_logvar(h)

    def decode(self,z):
        return self.decoder(z).view(-1,1,28,28)

    def forward(self,x):
        mu,logvar=self.encode(x)
        if self.variational:
            z=mu+torch.exp(0.5*logvar)*torch.randn_like(mu)	# N(mu,sigma^2)에서 z를 샘플링
        else:
            z=mu						# 입력마다 고정된 한 점 z
        return self.decode(z),mu,logvar

def train(model,n_epochs=5):
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    for epoch in range(n_epochs):
        for (x,) in loader:
            x_hat,mu,logvar=model(x)
            loss=F.binary_cross_entropy(x_hat,x,reduction='sum')	# 복원 오차
            if model.variational:	# 잠복 공간이 N(0,I)를 따르도록 하는 KL 항 추가
                loss+=-0.5*torch.sum(1+logvar-mu**2-torch.exp(logvar))
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        print('%s epoch %d: loss=%.2f'%('VAE' if model.variational else 'AE',epoch+1,loss.item()/len(x)))
    return model

ae=train(AutoEncoder(variational=False))	# 오토인코더 학습
vae=train(AutoEncoder(variational=True))	# 변이 오토인코더 학습

x_test,y_test=x_test[:5000],y_test[:5000]	# 테스트 샘플 5000개

with torch.no_grad():
    z_ae=ae.encode(x_test)[0]
    z_vae=vae.encode(x_test)[0]

plt.figure(figsize=(12,5))		# 테스트 샘플이 잠복 공간에 놓인 위치를 그림
for i,(name,z) in enumerate([('AE',z_ae),('VAE',z_vae)]):
    plt.subplot(1,2,i+1)
    plt.scatter(z[:,0],z[:,1],c=y_test,cmap='tab10',s=3); plt.colorbar()
    plt.title(name+' latent space')
plt.savefig('13-9_latent_space.png',
            dpi=300, bbox_inches='tight')
plt.show()
plt.show()

# 잠복 공간에서 임의의 z를 10개 뽑아 디코더로 새 영상 생성
lo,hi=z_ae.min(axis=0).values,z_ae.max(axis=0).values
z1=lo+(hi-lo)*torch.rand(10,zdim)	# AE: 분포를 모르므로 잠복 공간 범위 안에서 균일하게 뽑음
z2=torch.randn(10,zdim)			# VAE: 표준정규분포 N(0,I)에서 뽑음
plt.figure(figsize=(20,4))
with torch.no_grad():
    for i,(name,model,z) in enumerate([('AE',ae,z1),('VAE',vae,z2)]):
        gen=model.decode(z)
        for k in range(10):
            plt.subplot(2,10,i*10+k+1)
            plt.imshow(gen[k,0],cmap='gray'); plt.xticks([]); plt.yticks([])
            plt.title('(%.1f,%.1f)'%(z[k,0],z[k,1]),fontsize=9)
            if k==0: plt.ylabel(name)
plt.savefig('13-9_random_generation.png',
            dpi=300, bbox_inches='tight')
plt.show()
plt.show()


#실습 과제: AE와 VAE의 잠재 공간 보간
# 1. 서로 다른 숫자의 테스트 이미지 두 개 선택
np.random.seed(42)

i = np.random.randint(0, len(x_test))

# 첫 번째 이미지와 다른 숫자 선택
candidates = np.where(y_test != y_test[i])[0]
j = np.random.choice(candidates)

print("첫 번째 이미지:", y_test[i])
print("두 번째 이미지:", y_test[j])

# 2. 보간 비율 11개 생성
alpha = torch.linspace(0, 1, 11).unsqueeze(1)

# 3. AE와 VAE의 보간 결과 비교
plt.figure(figsize=(20, 5))

with torch.no_grad():

    for row, (name, model) in enumerate([
        ('AE', ae),
        ('VAE', vae)
    ]):

        # 두 이미지의 잠재 벡터 추출
        mu1, logvar1 = model.encode(x_test[i:i+1])
        mu2, logvar2 = model.encode(x_test[j:j+1])

        # 잠재 공간에서 11개 점 생성
        z = (1-alpha)*mu1 + alpha*mu2

        # Decoder를 통해 이미지 생성
        gen = model.decode(z)

        # 이미지 출력
        for k in range(11):

            plt.subplot(2, 11, row*11+k+1)

            plt.imshow(
                gen[k, 0].cpu().numpy(),
                cmap='gray'
            )

            plt.title(f'{alpha[k].item():.1f}')
            plt.xticks([])
            plt.yticks([])

            if k == 0:
                plt.ylabel(name, fontsize=12)

plt.suptitle(
    f'Latent Space Interpolation: {y_test[i]} to {y_test[j]}',
    fontsize=15
)

plt.tight_layout()
plt.savefig('13-9_interpolation.png',
            dpi=300, bbox_inches='tight')
plt.show()
plt.show()

# 실습 과제 결과 분석 및 주석
# 1. 실험 설정
# MNIST 테스트 데이터에서 숫자 6과 숫자 9를 선택하였다.
# 두 이미지의 정재 벡터를 추출할 뒤 alpha를 이용하여 11개의 중간 지점을 생성하였다.
# 2. AE 결과 분석
# AE는 alpha가 0~0.5까지 증가해도 숫자 6의 형태를 대부분 유지하였다.
# 이후 alpha가 증가하면서 숫자 형태가 점점 변화하여 숫자 9의 형태에 가까워졌다.
# 3. VAE 결과 분석
# VAE는 숫자 6에서 시작하여 여러 중간 형태를 거쳐 숫자 9로 변화하였다.
# AE와 비교했을 때 중간 지점에서 이미지 형태가 점진적으로 변화하는 모습을 보였다.
# 4. AE와 VAE의 차이점
# AE는 잠재 공간의 분포를 별도로 규제하지 않기 때문에 잠재 공간의 데이터 분포가 불규칙 할 수 있다.
# 즉, AE는 이미지를 잘 복원하는 것만 학습하고, 잠재 벡터들(이미지의 핵심 특성을 숫자로 압축하여 표현한 벡터)이 어떤 분포를 이루어야 하는지는 강제하지 않는다.
# 반면 VAE는 잠재 공간이 표준정규분포에 가까워지도록 학습한다.
# 따라서 이번 실습에서는 VAE가 AE보다 두 숫자 사이의 변화를 비교적 점진적으로 표현하는 결과를 보였다.