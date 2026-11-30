import numpy as np
from common.util import UnigramSampler
#개선점 1: 임베딩 계층 입력이 원 핫이기에 인덱싱을 통해서 가중치의 특정 행을 뽑아내어 은닉 뉴런을 형성

class Embedding:
    def __init__(self,W):
        #해당 임베딩 계층에 전달된 가중치 SET을 저장한다.
        self.params = [W]
        #해당 계층의 매개변수의 기울기들의 형상은 기울기 셋이랑 동일하다
        #그래서 가중치 set을 0으로 초기화 한 뒤에 형상을 저장한다.
        self.grads =[np.zeros_like(W)]
        #특정 임배딩 계층에서 추출할 가중치의 행 번호
        #(가중치가 의미 하는 것은 은닉 뉴런들의 SET이다) 
        self.idx = None
    #임베딩 계층의 순전파는 은닉 뉴런들을 즉, 가중치 셋의 하나의 행을 출력하는 것
    def forward(self,idx):
        # W 뒤에 쉼표를 넣는 것은 패킹을 푼다는 거 (생성자에서 배열로 만들라고 패킹됨 ㅋㅋ)
        W, = self.params
        self.idx = idx
        out = W[idx]
        return out 
        #순전파는 별 거 없군 !
    
    #dout은 앞의 계층으로부터 전달 받은 손실 변화량이다.
    def backward(self,dout):
        #생성자 때의 패킹 풀기 -> 근데 생각해 보니까 처음 생성자 때 패킹 풀고 받으면 안되나?
        #두번 풀어야 되는데
        dW, = self.grads
        dW[...] = 0

        #변수가 뽑히는 시점의 인덱스와 해당 인덱스의 값이 같이 들어감 = enumerate
        for i, word_id in enumerate(self.idx):
            #해당 가중치의 행의 변화량을 누적 =>그 이유는 여러 맥락들로 부터의 변화를
            #평균 내어 하나의 타깃을 위한 학습을 시키는 것이기 때문이다.
            dW[word_id] +=dout[i]
        #np.dot.at(dW,idx,dout)으로 간소화도 가능 (어차피 dout과 idx(어떤 맥락인지)는 대응되서 들어와서)
        return None

    # 시각화가 잘 안되는 부분 + 헷갈리는 부분
    # 하나의 임베딩 층 W(in)과 하나의 타깃을 위한 여러 맥락들의 Win은 서로 공유하며 
    # 같은 Win이다 ... 결국엔 목표하는 타깃은 하나고 이 Win은 우리가 원하는 해당 타깃의
    # 분산 표현이자 단어 임베딩 벡터이다. 그럼 결국에 이 Win 가중치 셋은 결국에 각 맥락에 대한 하나로 통합되는 과정이 필요하지 않을까 ?
    #아마 마지막 모델 계층에서 그런 과정이 있어야 겠지....?ㅇㅇ
    

    # 임베딩 계층에서 추출한 은닉 뉴런의 배열이 만약 100개고 말뭉치의 단어가 총 10000개 라면 
    # (1,100) X (100 X 10000)으로 100개의 뉴런이 10000개의 출력에 완전 연결이 되어서 맥락평균 뉴런이 
    # 모든 출력에 대해서 값을 가지지만 , Embeddingdot 계층에 타깃 레이블을 줘서 하나의 출력에 대한 가중치만 계산한다.
    # Wout 에서는 하나의 열의 sum 이 하나의 출력 뉴런을 의미한다 .
    
class EmbeddingDot:
    # 이후에 wout이 전치되어 들어오나 ? ㄴㄴ ...
    def __init__(self,W):
        #Embeddingdot 계층에서 스스로의 생성자로 초기화 하면 되지 왜 다른 계층의 초기화를 굳이 쓰지
        #1:행 뽑기 쓸라고 
        self.embed = Embedding(W)
        self.params = self.embed.params
        self.grads = self.embed.grads
        #순전파 시 계산 결과를 잠시 유지 하기 위한 파라미터
        self.cache = None
        #idx  = target 인덱스 ? 아니다 .... 임베딩을 하는 거니까 맥락의 원핫 1인 곳의 인덱스
        #아니네 들어오는 가중치 셋이 Wout이니까 h가 대응할 타깃의 원핫 1인 곳의 인덱스네
        #맥락이 여러개면 인덱스가 일차원에서 여러개고 미니배치면 2차원 인데 행 단위로 타깃이 다르겟지
        #이것도 아닌 게 맥락이 여러개면 어차피 h로 평균이 이미 난 것이고 미니배치를 해도 idx는 1차원 배열의 각 원소 하나가 
        #하나의 타깃이겠네
    def forward(self, h , idx):
        #뽑아낸 하나의 행 Wout의 하나의 열을 뽑아야 하는 거 아닌가 ? 
        #왜 target_W에서 하나의 행을 뽑지? 입력이 전치가 되어 있는 것인가 ?
        target_W = self.embed.forward(idx)
        out = np.sum(target_W * h, axis = 1)
        self.cache = (h, target_W)

        return out
    
    def backward(self, dout):
        #None 을 h와 뽑아낸 가중치 행에 넣는다.
        h, target_W = self.cache 
        #dout -> 1개의 타겟당 한 행 ,즉 원소 1개이므로 열로 세워야됨
        dout = dout.reshape(dout.shape[0], 1)
        dtarget_W = dout *  h        
        self.embed.backward(dtarget_W)
        dh = dout * target_W
        return dh

#공식 오픈 소스에서 가져옴
class SigmoidWithLoss:
    def __init__(self):
        self.params, self.grads = [], []
        self.loss = None
        self.y = None
        self.t = None

    def forward(self, x, t):
        self.t = t
        self.y = 1 / (1 + np.exp(-x))

        batch_size = self.t.shape[0]
        self.loss = -np.sum(
            t * np.log(self.y + 1e-7)
            + (1 - t) * np.log(1 - self.y + 1e-7)
        ) / batch_size

        return self.loss

    def backward(self, dout=1):
        batch_size = self.t.shape[0]
        dx = (self.y - self.t) * dout / batch_size
        return dx
    

class NegativeSamplingLoss:
    def __init__(self, W , corpus , power = 0.75 ,sample_size=5):
        self.sample_size = sample_size
        #부정 샘플 타겟 뽑는 샘플러 
        self.sampler = UnigramSampler(corpus,power,sample_size)
        #부정 샘플 개수 + 정답 샘플 1개로 계층 생성
        self.loss_layers = [SigmoidWithLoss() for _ in range(sample_size + 1)]
        self.embed_dot_layers = [EmbeddingDot(W) for _ in range(sample_size + 1)]
        
        self.params, self.grads = [], [] 

        # 계층의 가중치와 기울기 갱신 
        for layer in self.embed_dot_layers:
            self.params += layer.params
            self.grads += layer.grads

    def forward(self , h , target):
        # 타겟의 갯수가 몇개인지 확인 , 그만큼 배치 사이즈를 가져온다.
        batch_size = target.shape[0]
        # 부정 타겟 생성

        nagative_sample = self.sampler.get_nagative_sample(target)

        #순전파의 목적은 결국 임베딩 dot을 한 특정 가중치 행 하나와 타겟 인덱스의 dot를 확률로 변환하여 
        #손실을 계산하는 것이다.
        #긍정 타겟 기반 순전파
        score = self.embed_dot_layers[0].forward(h,target)
        correct_label = np.ones(batch_size,dtype = np.int32)
        loss = self.loss_layers[0].forward(score,correct_label)
        
        #부정 타겟 기반 순전파
        negative_label = np.zeros(batch_size, dtype = np.int32)
        for i in range(self.sample_size):
            #각 미니배치의 첫번째 부정 샘플을 한번에 계산
            negative_target = nagative_sample[:, i]
            score = self.embed_dot_layers[1+i].forward(h,negative_target)
            loss +=self.loss_layers[1+ i].forward(score,negative_label)

        return loss

    def backward(self , dout=1):
        dh = 0 
        for l0, l1 in zip(self.loss_layers, self.embed_dot_layers):
            dscore = l0.backward(dout)
            dh += l1.backward(dscore)

        return dh
    






            








    
    





