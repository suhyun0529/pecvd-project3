import pandas as pd

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC   # model.feature_importances_  없음 
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
import os
import matplotlib.font_manager as fm
warnings.filterwarnings('ignore')




# %%


def load_csv(CSV_PATH = "data/semi_process_data2.csv") :
    
    df =pd.read_csv(CSV_PATH, encoding = 'utf-8')
    
    #1. 결측치 / 단일값 컬럼 삭제
    df = df.dropna(axis = 1)
    df = df.drop(columns = [c for c in df.columns if df[c].nunique() <= 1])
    
    #2. Depo_THK, Particle 추가
    df['Depo_THK'] = df['POST THK AVG'] - df['PRE THK AVG']
    df['Particle'] = df['POST PC'] - df['PRE PC']
    df['Particle'] = df['Particle'].clip(lower = 0)# lower = 0 옵션을 주면 0을 최하한선으로 고정하겠다는 의미.
    
    def labeling_pro(target) :
        mean_val = df[target].mean()
        std_val = df[target].std()
        
        #3. 3시그마 경계값 설정 (상한선, 하한선)
        lower_limit = mean_val - 3 * std_val
        upper_limit = mean_val + 3 * std_val
        
        y = np.where((df[target] < lower_limit)|
                     (df[target] > upper_limit), 1, 0) #우량 = 0 (Negative), 불량 = 1 (Positive)
        return y
    
    df['Depo_THK_y'] = labeling_pro('Depo_THK')
    df['Particle_y'] = labeling_pro('Particle')
    
    return df


'''
df_ai = load_csv()
'''


# %%

def binary_model(df, target) :
    
    models = {
        
    
      # 1. 선형 및 확률 기반 모델
      "LogisticRegression": LogisticRegression(max_iter=1000, # 반복횟수
                                               C=0.5,  # 1 ~ 0 작을 수록 규제가 강해진다  
                                               class_weight={0: 1, 1: 32}, # 0: 우량(97%), 1(3%): 불량 비율 
                                               random_state=42),   # seed value
      
      # 2. 거리 및 커널 기반 모델
      # "SVM": SVC(probability=True, class_weight={0: 1, 1: 32}, random_state=42),
      "KNN": KNeighborsClassifier(),
      
      # 3. 앙상블 (배깅) : 
      # 복원 추출을 통해 여러 개의 서로 다른 샘플 데이터를 만들고(Bootstrap), 각각 학습시킨 뒤 결과를 하나로 합치는(Aggregating) 방법
      "RandomForestClassifier": RandomForestClassifier(n_estimators=100,    # 알상불 내부에 만들 결정 트리 개수 임
                                                       class_weight={0: 1, 1: 32},  # 1: 우량(97%), 0(3%): 불량 비율 
                                                       random_state=42),
      
      # 4. 앙상블 (부스팅) - 실무에서 가장 많이 쓰임
      # 이전 나무가 틀린 오차를 다음 나무가 순차적으로 보완해 나가는 '부스팅(Boosting)
      "XGBoost": XGBClassifier(
          scale_pos_weight=32,    # 0: 우량(97%), 1(3%): 불량 비율 
          eval_metric='logloss', 
          # logloss(교차 엔트로피 손실)는 모델이 예측한 확률이 실제 정답과 얼마나 다른지 패널티를 부여하며 계산합니다.
          # 0과 1을 분류하는 이진 분류(Binary Classification) 문제에서 가장 표준적이고 안정적인 평가지표
          random_state=42),
      
      
      "LightGBM":LGBMClassifier( 
          class_weight={0: 1, 1: 32},   # 1: 우량(97%), 0(3%): 불량 비율 
          random_state=42,
          verbosity=-1,               # 경고 메시지 출력 안 함
          n_estimators=100,           # 반복 횟수 (데이터가 적다면 조정) 오차를 보완해 나갈 순차적인 트리(부스팅 단계)의 개수
          learning_rate=0.05,         # 학습률 (조금 낮춰서 세밀하게 학습)
          num_leaves=15,              # 트리 복잡도 (데이터가 적으면 15~20으로 낮추기)
          min_child_samples=10,       # 리프 노드에 필요한 최소 데이터 (경고 방지용으로 조정)         
          importance_type='gain'      # 피처 중요도를 계산할 때 '이득(gain)' 기준 사용
          )
          # '''
          # 전체 데이터 수가 매우 많아서 3%에 해당하는 불량 데이터의 절대적인 개수가 수천 건 이상으로 충분하다면,
          # num_leaves=31,
          # min_child_samples=20,   # 데이터가 많으므로 최소 샘플 수도 늘려줌
          # '''
          }
    
    y = df[target + "_y"]
    anormal = np.sum(y == 1)
       
    #5. 결과 확인
    print("\n--- 라벨링 결과 요약 ---")
    print(anormal, (anormal/len(df)*100), '%') # 비율 확인 (약 3.3%가 1로 나와야 함)    
    
    #column 정리 해야함
    cols = df.columns
    feature_cols = df[cols].select_dtypes(include = 'number').columns.tolist()
    print(feature_cols)
    
    
    #1. 데이터 분할 (분류 모델이므로 stratify = y (유,불을 동일한 비율로) 권장)
    X_train, X_test, y_train, y_test = train_test_split(
        df[feature_cols], y, test_size = 0.2, random_state = 42, stratify = y)
    
    #2. 스케일러 선언 및 적용 정규화
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    
    results= []
    for name,model in models.items() :
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        pre = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        #결과 저장
        results.append({
            "Model명" : name,
            "model" : model,
            "scaler" : scaler,
            "Accuracy" : acc,
            "Precision" : pre,
            "Recall" : rec,
            "F1-Score" : f1, #정밀도와 재현율의 조화로운 평균값
            "y_pred" : y_pred,
            "feature_cols" : feature_cols})
        print(name, '예측불량', np.sum(y_pred == 1), '실제 불량', np.sum(y_test == 1))

    df_results = pd.DataFrame(results).sort_values(by = 'F1-Score', ascending = False)
    df_results = df_results.reset_index(drop = True)
    print(df_results[['Model명', 'Accuracy', 'Precision', 'Recall', 'F1-Score']])
    
    
    #파일로 저장
    
    setmodel = df_results.loc[0]
    t_name = setmodel['Model명']
    print(t_name)
    
    # import joblib
    joblib.dump(setmodel, f'model/binary_{target}.pkl')
    
    return df_results[['Model명', 'Accuracy', 'Precision', 'Recall', 'F1-Score']]
'''
binary_model(df_ai, 'Depo_THK')
binary_model(df_ai, 'Particle')
'''


# %%

def binary_predict(df, target) :
    results = joblib.load(f'model/binary_{target}.pkl')
    model = results['model']
    scaler = results['scaler']
    name = results['Model명']
    feature_cols = results["feature_cols"]
    
    # 1.피처 중요도 추출 및 데이터프레임 변환
    importance_df = pd.DataFrame({
        'Featrue' : feature_cols,
        'Importance' : model.coef_[0]
        })
    
    # 2. 중요도 피처 내림차순 정렬
    importance_df = importance_df\
        .sort_values(by = 'Importance', ascending = False).reset_index(drop = True)
        
    print(importance_df)
    
    y=df[target+"_y"]
    X_scaled=scaler.transform(df[feature_cols])
    
    y_pred=model.predict(X_scaled)
    df_anormal = df[(y_pred==1)] # 0: 우량, 1: 불량
    print(df_anormal.head())
    cm=confusion_matrix(y,y_pred) #혼동 행렬
    print(cm, "===========")
    #return name, cm, df_anormal, umportance_df
    

'''
binary_predict(df_ai, 'Depo_THK')
'''

#%%
def linear_model(df, target):
    
    models = {
    # 1. 기본 선형 회귀 (기준점 설정용, 규제 없음)
    "LinearRegression": LinearRegression(),
    
    # 2. L2 규제 회귀 (모든 피처를 유지하되, 계수 크기를 줄여 과적합 방지)
    "Ridge(L2)": Ridge(
        alpha=10.0  # 데이터가 5,000개로 적은 편이므로 규제 강도를 살짝 높여(1.0 -> 10.0) 일반화 성능 확보
    ),
    
    # 3. L1 규제 회귀 (중요하지 않은 피처의 가중치를 0으로 만들어 자동 변수 선택)
    "Lasso(L1)": Lasso(
        alpha=1.0   # 피처가 너무 많을 때 효과적이며, 불필요한 노이즈 변수 제거에 도움
    ),
    
    # 4. 혼합 규제 (L1과 L2의 장점을 절반씩 결합)
    "ElasticNet": ElasticNet(
        alpha=1.0, 
        l1_ratio=0.5
    ),
    
    # 5. 배깅 앙상블 회귀 (이상치 노이즈에 강함)
    "RandomForestRegressor": RandomForestRegressor(
        n_estimators=100,
        max_depth=6,          # 5,000개 데이터에서 트리가 너무 깊어져 3% 이상치를 억지로 외우는 것 방지
        min_samples_leaf=5,   # 리프 노드에 최소 5개 이상의 샘플이 있도록 제한하여 오버피팅 차단
        random_state=42
    ),
    
    # 6. 부스팅 앙상블 회귀 (XGBoost)
    "XGBoost": XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,   # 3%의 미세한 변화를 정밀하게 추적하기 위해 학습률 하향 (0.1 -> 0.05)
        max_depth=4,          # 과적합 방지를 위해 트리 깊이를 얇게 조정
        random_state=42
    ),
    
    # 7. 부스팅 앙상블 회귀 (LightGBM)
    "LightGBM": LGBMRegressor(
        n_estimators=100,
        learning_rate=0.05,   # 세밀한 보폭
        num_leaves=15,        # 5,000개 데이터 규모에 맞게 트리 복잡도를 31에서 15로 축소
        min_child_samples=10, # 적은 데이터 영역(3%)도 최소한의 규칙으로 반영될 수 있도록 설정
        verbosity=-1,
        random_state=42
    )}
    
    y = df[target + "_y"]
    
    #column 정리 해야함
    cols = df.columns
    feature_cols = df[cols].select_dtypes(include = 'number').columns.tolist()
    print(feature_cols)
    
    #1. 데이터 분할 (분류 모델이므로 stratify = y (유,불을 동일한 비율로) 권장)
    X_train, X_test, y_train, y_test = train_test_split(
        df[feature_cols], y, test_size = 0.2, random_state = 42, stratify = y)
    
    #2. 스케일러 선언 및 적용 정규화
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train) # Train 데이터로 fit & transform
    X_test_scaled = scaler.transform(X_test) # Test 데이터는 transform만
    
    results = []
    
    for name,model in models.items() :
        model.fit(X_train_scaled, y_train) # 학습 0,1
        y_pred = model.predict(X_test_scaled) # 예측
        
        # results 리스트에 append 하시면 됩니다
        # 성능 지표 계산
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        # 결과 저장
        results.append({
            "Model명" : name,
            "model" : model,
            "scaler" : scaler,
            "MAE" : mae, #MAE (Mean Absolute Error, 평균 절대 오차)
            "RMSE" : rmse, #RMSE (Root Mean Squared Error, 평균 제곱근 오차)
            "R2 Score" : r2, #R2 Score(R-squared, 결정 계수)
            "y_test" : y_test, 
            "y_pred" : y_pred,
            "feature_cols" : feature_cols})
        
    # 4. 결과 테이블 생성 및 출력 (R2 Score가 높을수록 좋은 모델)
    df_results = pd.DataFrame(results).sort_values(by='R2 Score', ascending=False)
    df_results = df_results.reset_index(drop = True)
 
    #파일로 저장   
    setmodel = df_results.loc[0]
    t_name = setmodel['Model명']
    print(t_name)
    
    # import joblib
    joblib.dump(setmodel, f'model/linear_{target}.pkl')
    print(df_results[['Model명','MAE', 'RMSE', 'R2 Score']])
        


'''
linear_model(df_ai, 'Depo_THK')
linear_model(df_ai, 'Particle')
'''

#%%
def linear_predict(df, target, sigma):
    results = joblib.load(f'model/linear_{target}.pkl')
    model = results['model']
    scaler = results['scaler'] # 정규화 자료
    name = results['Model명']
    feature_cols = results["feature_cols"] # model 생성 시 기준 columns
    
    y_true=df[target]
    
    X_scaled=scaler.transform(df[feature_cols])
    y_pred=model.predict(X_scaled)
    
    # 2.잔차(오차) 계산
    residuals = y_true - y_pred
    # 3. 오차의 표준편차(sigma) 계산
    residuals_mean = np.mean(residuals)
    residuals_std = np.std(residuals)
    # 4. 이상치 판단 임계치 설정 (1.5 sigma 원칙 적용)
    threshold_upper = residuals_mean + (sigma*residuals_std)
    threshold_lower = residuals_mean - (sigma*residuals_std)
    print(threshold_upper, threshold_lower )
    
    is_outlier = ((residuals <=  threshold_upper) & (residuals >=  threshold_lower))
    
    df_result = pd.DataFrame({
        'Actual': y_true, #df[target]와 같음
        'Predicted': y_pred,
        'Residual': residuals,
        'Is_Outlier': is_outlier.astype(int)}) #True/False를 1/0으로 변환
        
    df_result=pd.concat([df[feature_cols], df_result], axis=1)
    
    #6. 이상치 데이터만 뽑아내기(대시보드 출력용 df_anormal 생성)
    df_anormal = df_result[df_result['Is_Outlier'] == 0]
    print(df_anormal.head())
    
    
'''
linear_predict(df_ai, 'Depo_THK', 1.5)
'''

