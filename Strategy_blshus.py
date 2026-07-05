import time
from datetime import datetime as dt
from datetime import timedelta
import pandas as pd
import warnings
import yfinance as yf
import numpy as np
import logging
import ta
import pandas_market_calendars as mcal
import pytz
import talib as tab
from datetime import datetime
from datetime import date 
import pandas_ta as tap
import pickle
import re
import os
from statsmodels.tsa.stattools import adfuller


import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

pd.set_option('display.max_rows', None)    
pd.set_option('display.max_columns', None)


from tigeropen.common.consts import (Language,                  
                                    Market,                   
                                    BarPeriod,                                                
                                    QuoteRight)                              
from tigeropen.tiger_open_config import TigerOpenClientConfig
from tigeropen.common.util.signature_utils import read_private_key
from tigeropen.trade.trade_client import TradeClient
from tigeropen.quote.quote_client import QuoteClient
from tigeropen.common.consts import SecurityType, Currency
from tigeropen.common.util.contract_utils import stock_contract
from tigeropen.common.util.contract_utils import option_contract, option_contract_by_symbol
from tigeropen.common.exceptions import ApiException
from tigeropen.common.util.order_utils import (market_order,                       
                                                limit_order,                      
                                                stop_order,                      
                                                stop_limit_order,                      
                                                trail_order,                              
                                                order_leg)  


warnings.filterwarnings('ignore')

class Transaction:
    def __init__(self, data):
        self.data = data
    
    def to_dict(self):
        return self.data
    
def check_condition(condition):
    if isinstance(condition, pd.Series):
        return condition.all()
    else:
        return condition
    
def adjust_transaction_date(row):
    if 0 <= row.hour < 4:
        adjusted_date = row - pd.Timedelta(days=1)
        return adjusted_date
    else:
        return row

def download_and_check_ticker(symbol,new_df,stored_df=None):

    new_df.index = pd.to_datetime(new_df.index)
    stored_df.index = pd.to_datetime(stored_df.index)
    if stored_df is not None:
        last_stored_row = stored_df.iloc[-1]
        last_stored_time = last_stored_row.name
        last_stored_close = last_stored_row['Close']

        last_new_row = new_df.iloc[-1]
        last_new_time = last_new_row.name
        last_new_close = last_new_row['Close']

        if last_stored_time == last_new_time and last_stored_close == last_new_close:
            print(f"No changes detected at {last_stored_time}. Keeping DataFrame as-is.")
            return stored_df, last_stored_time, last_stored_close
        elif last_stored_time == last_new_time and last_stored_close != last_new_close:
            print(f"Price changes detected at {last_stored_time}. Keeping DataFrame as-is.")
            return stored_df, last_stored_time, last_stored_close
        elif last_stored_time != last_new_time :
            print(f"New time added .")
            new_df.to_csv(f"{symbol}_data.csv")
            return new_df, last_new_time, last_new_close

def extract_latest_value_with_condition(df): 
    
    df.set_index('Date', inplace=True)
    df.index = pd.to_datetime(df.index, errors='coerce', dayfirst=True)

    if df.index.isna().any():
        df = df[~df.index.isna()]

    latest_date = df.index.max().date()
    print("Latest date:", latest_date)
    
    latest_date_rows = df[df.index.date == latest_date]
    
    sl_rows = latest_date_rows[(latest_date_rows['SL_triggered'] == 1) | (latest_date_rows['SL_triggered'] == -1)]
    tp_rows = latest_date_rows[(latest_date_rows['TP_triggered'] == 1) | (latest_date_rows['TP_triggered'] == -1)]
    slr_r = latest_date_rows[(latest_date_rows['SL_trig'] == 1) | (latest_date_rows['SL_trig'] == -1)]

   
    sl_result = sl_rows['SL_triggered'].iloc[-1] if not sl_rows.empty else None
    tp_result = tp_rows['TP_triggered'].iloc[-1] if not tp_rows.empty else None
    sl_r = slr_r['SL_trig'].iloc[-1] if not slr_r.empty else None
    
    return sl_result, tp_result,sl_r

def calc(df):
    from datetime import time
    df['pos'] = 0                               
    current_pos = 0                                    
    entry_close = None
    df['SL_trig']=0

    for i in range(len(df)):
        close, gpos, ppos,smsignal,atr,current_time = df.iloc[i][['Close','Gpos', 'Ppos','SMSignal','ATR','CurrentTime']]
        current_time = pd.to_datetime(current_time).time()

        if (gpos == ppos ==1 and smsignal == -1) and current_pos==0 :
            current_pos = 1
            entry_close = close
        elif (gpos == ppos ==-1 and smsignal == 1) and current_pos==0 :
            current_pos = -1
            entry_close = close
        elif current_pos == 1 and ((ppos == -1 )):
            current_pos = 0
            df.at[i, 'SL_trig'] = 1 if close < entry_close else 0
        elif current_pos == -1 and ((ppos == 1 )):
            current_pos = 0
            df.at[i, 'SL_trig'] = -1 if close > entry_close else 0

        df.at[i, 'pos'] = current_pos
        
    return df

def vwma(df, price_col='Close', volume_col='Volume', length=20):
    pv = df[price_col] * df[volume_col]
    vwma = pv.rolling(length).sum() / df[volume_col].rolling(length).sum()
    return vwma

def calc2(df):
    from datetime import time
    df['epos'] = 0                               
    df['tp_value'] = 0
    df['sl_value'] = 0
    current_pos = 0                                    
    tp=0
    sl=0
    df['TP_triggered']=0
    df['SL_triggered']=0
    tptrigger=0
    sltrigger=0

    for i in range(len(df)):
        close, gpos, ppos,smsignal,csm,atr,cg,wic,ph,pl,mrr,current_time = df.iloc[i][['Close','Gpos', 'Ppos','SMSignal','CSM','ATR','Color','Wick','prehigh','prelow','mr','CurrentTime']]
        current_time = pd.to_datetime(current_time).time()

        if (gpos == ppos == cg == wic == pl ==1 and (smsignal == -1 or csm==-1)) and current_pos==0 and current_time >= time(9, 35) :
            current_pos = 1
            tp = (1+0.0087) * close
            sl = (1-0.015) * close
            tptrigger,sltrigger=0,0
        elif (gpos == ppos == cg == wic ==ph ==-1 and (smsignal == 1 or csm==1)) and current_pos==0 and current_time >= time(9, 35) :
            current_pos = -1
            tp = (1-0.01) * close
            sl = (1+0.015) * close
            tptrigger,sltrigger=0,0
        elif current_pos == 1 and ((ppos == -1 )):
            current_pos = 0
            tp,sl=0,0
            tptrigger=1
        elif current_pos == -1 and ((ppos == 1 )):
            current_pos = 0
            tp,sl=0,0
            tptrigger=-1
        elif current_pos == 1:
            if close > tp and not close < sl:
               tptrigger=1
            elif close < sl and not close > tp:
                sltrigger=1
        elif current_pos == -1:
            if close < tp and not close > sl:
                tptrigger=-1
            elif close > sl and not close < tp:
                sltrigger=-1

        df.at[i, 'epos'] = current_pos
        df.at[i, 'tp_value'] = tp
        df.at[i, 'sl_value'] = sl
        df.at[i, 'TP_triggered'] = tptrigger
        df.at[i, 'SL_triggered'] = sltrigger
        
    df['strategy_returns'] = df['pos'].shift(1) * df['Close'].pct_change()
    df['cumulative_returns'] = (1 + df['strategy_returns']).cumprod()

    return df

def calculate_realtime_srposition(df, window=25, tolerance=0.002):
    """
    Vectorized real-time support/resistance position using only past data.
    - SRPosition = 1 if Close > rolling max (breakout)
    - SRPosition = -1 if Close < rolling min (breakdown)  
    - SRPosition = -1 if High >= rolling max and Close < rolling max - tolerance (resistance rejection)
    - SRPosition = 1 if Low <= rolling min and Close > rolling min + tolerance (support rejection)
    - Otherwise, carry forward last position
    """

    df['High_Pivot'] = np.nan
    df['Low_Pivot'] = np.nan

    
    df['RollingHigh'] = df['High'].rolling(window=window, min_periods=1).max().shift(1)
    df['RollingLow'] = df['Low'].rolling(window=window, min_periods=1).min().shift(1)

    df['High_Pivot'] = df['RollingHigh']
    df['Low_Pivot'] = df['RollingLow']


    df['Resistance'] = df['RollingHigh'].ffill()
    df['Support'] = df['RollingLow'].ffill()

    prev_close = df['Close'].iloc[-2]
    current_close = df['Close'].iloc[-1]
    

    resistance_reject = (
        (df['High'] >= df['RollingHigh']) & 
        (df['Close'] < (df['RollingHigh'] - (tolerance * df['RollingHigh']))) &
        (df['Close'].shift(1) < df['RollingHigh'].shift(1))                                     
    )
    

    support_reject = (
        (df['Low'] <= df['RollingLow']) & 
        (df['Close'] > (df['RollingLow'] + (tolerance * df['RollingLow']))) &
        (df['Close'].shift(1) > df['RollingLow'].shift(1))                                   
    )

    
    df['SRPosition'] = np.select(
        [
            df['Close'] > df['RollingHigh'],                  
            df['Close'] < df['RollingLow'],                    
            resistance_reject,                                             
            support_reject                                             
        ],
        [
            1,         
            -1,         
            -1,                                
            1                              
        ],
        default=np.nan
    )
    
    df['SRPosition'] = df['SRPosition'].ffill().fillna(0)
    
    return df


def calculate_support_resistance_positions(df, left_bars=50, right_bars=50):
    df['High_Pivot'] = np.nan
    df['Low_Pivot'] = np.nan
    df['Resistance'] = np.nan
    df['Support'] = np.nan
    df['SRPosition'] = np.nan                                   
    df['Volume_Osc'] = np.nan
    volume_thresh=20

        


    for i in range(left_bars, len(df)):
        window_high = df['High'].iloc[i - left_bars:i + 1]                       
        window_low  = df['Low'].iloc[i - left_bars:i + 1]

        if df['High'].iloc[i] == window_high.max():
            df.iloc[i, df.columns.get_loc('High_Pivot')] = df['High'].iloc[i]
        if df['Low'].iloc[i] == window_low.min():
            df.iloc[i, df.columns.get_loc('Low_Pivot')] = df['Low'].iloc[i]

    df['Low_Pivot'] = df['Low_Pivot']
    df['High_Pivot'] = df['High_Pivot']
    df['Resistance'] = df['High_Pivot'].ffill()
    df['Support'] = df['Low_Pivot'].ffill()
 
    for i in range(len(df)):
        current_position = None
        
        if i > 1:
            if df['Close'].iloc[i] >= df['High_Pivot'].iloc[i] * 0.98:                                  
                current_position = -1               
            elif (df['Close'].iloc[i] >= df['Low_Pivot'].iloc[i] ):
                current_position = 1 

        if current_position is not None:
            df.iloc[i, df.columns.get_loc('SRPosition')] = current_position

    df['SRPosition'] = df['SRPosition'].ffill().fillna(0)                                                       
    
    return df
 

def calculate_pivots_and_ghost_levels(df, length=50):
    df['Pivot_High'] = np.nan
    df['Pivot_Low'] = np.nan
    df['Ghost_Level'] = np.nan
    df['GPosition'] = 0                                      
    df['Max_High'] = np.nan                              
    df['Max_Low'] = np.nan                              
    
    max_price = -np.inf
    min_price = np.inf
    last_pivot_high = None
    ghost_level = np.nan
    
    for i in range(len(df)):
        start = max(0, i - length)
        end = min(len(df), i + length + 1)
        
        high_window = df['High'][start:end]
        low_window = df['Low'][start:end]
        
        df.iloc[i, df.columns.get_loc('Max_High')] = high_window.max()
        df.iloc[i, df.columns.get_loc('Max_Low')] = low_window.min()
        
        if df['High'].iloc[i] == high_window.max():
            df.iloc[i, df.columns.get_loc('Pivot_High')] = df['High'].iloc[i]
            df.iloc[i, df.columns.get_loc('GPosition')] = -1               
            max_price = df['High'].iloc[i]
            ghost_level = max_price
            last_pivot_high = True
        
        elif df['Low'].iloc[i] == low_window.min():
            df.iloc[i, df.columns.get_loc('Pivot_Low')] = df['Low'].iloc[i]
            df.iloc[i, df.columns.get_loc('GPosition')] = 1              
            min_price = df['Low'].iloc[i]
            ghost_level = min_price
            last_pivot_high = False
        
        if not pd.isna(ghost_level):
            if last_pivot_high:
                min_price = min(min_price, df['Low'].iloc[i])
                df.iloc[i, df.columns.get_loc('Ghost_Level')] = (
                    min_price if df['Low'].iloc[i] < max_price else ghost_level
                )
            else:
                max_price = max(max_price, df['High'].iloc[i])
                df.iloc[i, df.columns.get_loc('Ghost_Level')] = (
                    max_price if df['High'].iloc[i] > min_price else ghost_level
                )
    df['GPosition'] = df['GPosition'].replace(0, np.nan).ffill().fillna(0)
    return df

    

def add_max_diff_columns(df, flow_column='positions', mark_column='Close'):
    df[mark_column] = pd.to_numeric(df[mark_column], errors='coerce')

    df['Logic'] = None                                                               
    df['Output'] = None                                                        
    group_start = None                                                   
    group_flow = None                                                             
    max_diff = 0                                   

    for index, row in df.iterrows():
        current_flow = row[flow_column]
        current_mark = row[mark_column]

        if pd.isna(current_mark):
            continue

        if group_flow is None or current_flow != group_flow:
            if group_flow is not None and df.index.get_loc(index) > 0:
                prev_index = df.index[df.index.get_loc(index) - 1]
                df.at[prev_index, 'Output'] = max_diff
            else:
                prev_index = df.index[df.index.get_loc(index) - 1]
                df.at[prev_index, 'Output'] = max_diff
            
            group_start = current_mark
            group_flow = current_flow
            max_diff = 0                                                

        diff = current_mark - group_start

        if current_flow == 1:                 
            df.at[index, 'Logic'] = diff
            max_diff = max(max_diff, diff)
        elif current_flow == -1:                 
            df.at[index, 'Logic'] = -diff
            max_diff = max(max_diff, -diff)

    df.at[df.index[-1], 'Output'] = max_diff

    return df
        
   

def get_recent_ppos_group(df):
    recent_ppos = df['Ppos'].iloc[-1]
    mask = (df['Ppos'][::-1] != recent_ppos).cumsum()
    recent_group = df.iloc[-(mask == 0).sum():]
    return recent_group

def trend_average_and_direction_dynamic(df, n=4): 
    recent_ppos = df['Ppos'].iloc[-1]
    mask = (df['Ppos'][::-1] != recent_ppos).cumsum()
    recent_group = df.iloc[-(mask == 0).sum():].copy()
    
    recent_group['avg_price'] = float('nan') 
    recent_group['trend'] = float('nan')

    available_candles = len(recent_group)

    if available_candles > 0:                                      
        avg_price = recent_group['Close'].iloc[max(-available_candles, -n):].mean()                                 
        current_price = recent_group['Close'].iloc[-1]

        if current_price > avg_price:
            trend = 1
        elif current_price < avg_price:
            trend = -1
        else:
            trend = 0

        recent_group.iloc[-1, recent_group.columns.get_loc('avg_price')] = avg_price
        recent_group.iloc[-1, recent_group.columns.get_loc('trend')] = trend

    return recent_group
 

def find_swing_levels(df,lookback=2):
        df['Swing_High'] = np.nan
        df['Swing_Low'] = np.nan
        
        for i in range(lookback, len(df) - lookback):
            if df['Close'].iloc[i] > df['Close'].iloc[i -lookback:i].max() and df['Close'].iloc[i] > df['Close'].iloc[i + 1:i + 1 + lookback].max():
                df['Swing_High'].iloc[i] = df['Close'].iloc[i]
            if df['Close'].iloc[i] < df['Close'].iloc[i - lookback:i].min() and df['Close'].iloc[i] < df['Close'].iloc[i + 1:i + 1 + lookback].min():
                df['Swing_Low'].iloc[i] = df['Close'].iloc[i]
        
        df['Last_Swing_High'] = df['Swing_High'].ffill()
        df['Last_Swing_Low'] = df['Swing_Low'].ffill()
        
        df['Breaks_Swing_High'] = df['Close'] > df['Last_Swing_High']
        df['Breaks_Swing_Low'] = df['Close'] < df['Last_Swing_Low']
        
        return df

def atr_exhaustion_vectorized(df, atr_col='ATR', atr_multiple=1, latch_bars=4):
    df = df.copy()

    session_open = df['Open'].iloc[0]
    atr = df[atr_col]

    cum_high = df['High'].cummax()
    cum_low = df['Low'].cummin()

    move_from_open = df['Close'] - session_open
    move_from_cum_low = df['Close'] - cum_low
    sell_signal = ((move_from_open >= atr * atr_multiple) | 
                     (move_from_cum_low >= atr * atr_multiple))

    move_from_cum_high = df['Close'] - cum_high
    buy_signal = ((move_from_open <= -atr * atr_multiple) | 
                      (move_from_cum_high <= -atr * atr_multiple))

    df['atr_exhaustion_signal'] = np.select(
            [buy_signal, sell_signal],
            [1, -1],
            default=0
        )

    buy_latch = df['atr_exhaustion_signal'].rolling(window=latch_bars, min_periods=1).max()
    sell_latch = df['atr_exhaustion_signal'].rolling(window=latch_bars, min_periods=1).min()

    df['latched_signal'] = np.select(
            [buy_latch == 1, sell_latch == -1],
            [1, -1],
            default=0
        )
    return df

    
def detect_uptrend_retest(df,ma=5,tolerance=0.002):
    df = df.copy()
    df['MAV']=df['Close'].rolling(ma).mean()
    df['uptrend']=(df['Close']>df['MAV']).astype(int)
    df['retest']=((df['Close']<df['MAV']*(1+tolerance)) &\
                  (df['Close']>df['MAV']*(1-tolerance))).astype(int)
    df['Bounce']=((df['retest'].shift(1)==1) & (df['Close']>df['Close'].shift(1))).astype(int)
    df['long_signal']=((df['uptrend'].shift(2)==1) & (df['retest'].shift(1)==1) & (df['Bounce']==1)).astype(int)

    df['downtrend']=(df['Close']<df['MAV']).astype(int)
    df['retest_short']=((df['Close']>df['MAV']*(1-tolerance)) &\
                        (df['Close']<df['MAV']*(1+tolerance))).astype(int)
    df['drop']=((df['retest_short'].shift(1)==1) & (df['Close']<df['Close'].shift(1))).astype(int)
    df['short_signal']=((df['downtrend'].shift(2)==1) & (df['retest_short'].shift(1)==1) & (df['drop']==1)).astype(int)
    
    return df


def calculate_vwap(df):
    df["Typical_Price"] = (df["High"] + df["Low"] + df["Close"]) / 3
    df["Cum_Volume"] = df["Volume"].cumsum()
    df["Cum_Volume_Price"] = (df["Typical_Price"] * df["Volume"]).cumsum()
    df["VWAP"] = df["Cum_Volume_Price"] / df["Cum_Volume"]
    df['Avg_vole']= df['Volume'].rolling(5).mean() 
    df["VG"] = np.where(
        (df["Close"] > df["VWAP"].shift(1)) & (df["Close"] > df["VWAP"]), 1, 
        np.where((df["Close"] < df["VWAP"].shift(1)) & (df["Close"] < df["VWAP"]), -1, 0) 
        )
    return df 

    
    
def get_zone(price, zones):
    for label, lower, upper in zones:
        if lower < price < upper:
            return label
    return None


class Strategy:
    symb = {}
    tp = {}
    sl = {}
    enter = 0
    last_date = None
    en2 = 0
    rsl = 0
    rtp = 0
    today_ind = pd.DataFrame([])
    rtime = {}
    entry_time = {}
    last_date2 = {}
    last_sup = {}
    last_res = {}
    piv ={}
    r1={}
    r2={}
    r3={}
    r4={}
    r5={}
    s1={}
    s2={}
    s3={}
    s4={}
    s5={}
    sticky_zone = {}
    pivcross = {}
    last_close={}
    yes_open={}
    yes_mean={}
    today_close={}
    today_open={} 
    max_close={}
    min_close={}
    last_date3 = {}
    access_token= None
    bb_triggered_today={}
    
    ticker_returns = {}                                                          
    high_priority_waiting = False                                               
    HIGH_RETURN_THRESHOLD = 1.22                                             
    





    def __init__(self,symbol,mv,sd,sm,ln,dec,buy,sell,df3,rate,earnings_date,div_date,earnings_diff,div_diff):
       
        self.symbol = symbol
        self.mv=mv
        self.sd=sd
        self.sm=sm
        self.ln=ln
        self.initial_position = False
        self.current_position = 0
        self.sign = np.nan
        self.qty = 0
        self.position_quantity = 0
        self.pnl = 0
        self.buyq = buy
        self.sellq = sell
        self.res=None
        self.rate = rate
        self.new_signal = None
        self.lar=0
        self.lr=0
        self.df3=df3
        self.earnings_date = earnings_date
        self.div_date = div_date
        self.earnings_diff = None if earnings_diff in (None, "N/A", "None") else earnings_diff
        self.div_diff      = None if div_diff      in (None, "N/A", "None") else div_diff


        self.current_date = dt.now().strftime('%Y%m%d')
        self.read_private_key()
        self.df = pd.DataFrame([])
        self.results_df = pd.DataFrame([])
        self.samedate = False
        self.dec=dec
        self.get_client_config()
        self.find_quantity()
        self.retrieve_data2()
        self.retrieve_data()
        if not self.compute_indicators2():
            return                              
        self.generate_signals2()
        self.place_order()
        today = date.today()
        if Strategy.last_date != today:
            Strategy.enter = 0
            Strategy.rsl = 0
            Strategy.rtp = 0
            Strategy.last_date = today
            Strategy.en2=0
            Strategy.symb = {}
            Strategy.rtime={}
        if self.symbol not in Strategy.symb:
            Strategy.symb[self.symbol] = 0
            Strategy.tp[self.symbol] = 0
            Strategy.sl[self.symbol] = 0
            Strategy.rtime[self.symbol] = "00:00:00"
            Strategy.entry_time[self.symbol] = datetime.now()

    
    def to_dict(self):
        return self.data
    
       
    def read_private_key(self):
        with open(r'key.pem', 'r') as file:
            self.private_key = file.read()
        return self.private_key  
    
    def download(self):
        self.list1=['IYH','IHF','CWEB']
        data = yf.download(self.list1, period='100d',interval='1h')['Close']
        return data
    


    
    
    def has_saved_positions(self):
        today_date = datetime.today().strftime('%Y-%m-%d')
        pickle_file = f"live1/position_int_{today_date}.pkl"

        if os.path.exists(pickle_file):
             with open(pickle_file, "rb") as f:
                 data = pickle.load(f)

             if isinstance(data, dict):
                 position_data = data.get('positions', data)
                 return 1 if any(value in (1, -1) for value in position_data.values()) else 0
        return 0

    



            
            

    def save_position_pickle(self, position_value):
        today_date = datetime.today().strftime('%Y-%m-%d')
        pickle_file = f"live1/position_int_{today_date}.pkl"
        
        if os.path.exists(pickle_file):
            with open(pickle_file, "rb") as f:
                data = pickle.load(f)
        else:
            data = {}

        if isinstance(data, dict) and 'positions' in data:
            data['positions'][self.symbol] = position_value
        else:
            data[self.symbol] = position_value

        with open(pickle_file, "wb") as f:
            pickle.dump(data, f)


    def load_position_pickle(self):
        today_date = datetime.today().strftime('%Y-%m-%d')
        pickle_file = f"live1/position_int_{today_date}.pkl"

        if os.path.exists(pickle_file):
            with open(pickle_file, "rb") as f:
                data = pickle.load(f)

            if isinstance(data, dict):
                position_data = data.get('positions', data)
                return position_data.get(self.symbol, 0)
        return 0



    def load_opt_position_pickle(self):
        today_date = datetime.today().strftime('%Y-%m-%d')
        pickle_file = f"option_position.pkl"
        if os.path.exists(pickle_file):
            with open(pickle_file, "rb") as f:
                data = pickle.load(f)
                return data.get('position', 0)                                
        else:
            return 0                                 
        
    def load_pnl_pickle(self):
        today_date = datetime.today().strftime('%Y-%m-%d')
        pickle_file = f"live1/position_int_{today_date}.pkl"
        if os.path.exists(pickle_file):
            with open(pickle_file, "rb") as f:
                data = pickle.load(f)
            return data.get('pnl', {}).get(self.symbol, {}).get('unrealized', 0.0)
        else:
            return 0.0


    def load_close_pickle(self):
        today_date = datetime.today().strftime('%Y-%m-%d')
        pickle_file = f"live1/position_int_{today_date}.pkl"
        if os.path.exists(pickle_file):
            with open(pickle_file, "rb") as f:
                data = pickle.load(f)
            return data.get('close', {}).get(self.symbol, {}).get('close', 0.0)
        else:
            return 0.0


    def load_pnlp_pickle(self):
        today_date = datetime.today().strftime('%Y-%m-%d')
        pickle_file = f"live1/position_int_{today_date}.pkl"
        if os.path.exists(pickle_file):
            with open(pickle_file, "rb") as f:
                data = pickle.load(f)
            return data.get('pnlp', {}).get(self.symbol, {}).get('unrealizedpnlp', 0.0)
        else:
            return 0.0


    
    def pre_test(self):
 
        self.adflist=[]
        for ticker in self.list1:
            try:
                if ticker in self.data.columns:
                    self.adf_result = adfuller(self.data[ticker].dropna(), maxlag=1)
                    if round(self.adf_result[0], 2) < -2.59:
                        self.adflist.append(ticker)
                    else:
                        print(f"No data for ticker: {ticker}")
            except Exception as e:
                print(f"Error processing {ticker}: {e}")
                
        mv = np.arange(5, 55, 5) 
        sd = np.arange(0.5, 1.5,0.1)
        
        self.results_df = pd.DataFrame(columns=['ticker', 'mv', 'sd', 'return'])
        self.data_table = pd.DataFrame(index=sd, columns=mv)
        for tic in self.adflist:
            for m in mv:
                for s in sd:
                    data,return_value = self.mean_rev(m,s)
                    self.data_table.at[s, m] = return_value
                    self.data2 = pd.DataFrame({'ticker': [tic], 'mv': [m], 'sd': [s], 'return': [return_value]})
                    self.results_df = pd.concat([self.results_df, self.data2], ignore_index=True)
                    self.filtered_df =self.results_df.loc[self.results_df['return'] >= 7].sort_values(by='return', ascending=False)
        print(self.filtered_df)
        
        
    def retrieve_data(self):
        
         
         

        

 
        


       
         self.df = self.df3 
         self.df.index = pd.to_datetime(self.df.index)


    def retrieve_data2(self):
        import requests
        import pandas as pd
        from datetime import datetime
        from datetime import timedelta
        from datetime import time

        for attr in [Strategy.piv, Strategy.r1, Strategy.s1, Strategy.r2, Strategy.s2,Strategy.s3,Strategy.s4,Strategy.s5,Strategy.r3,Strategy.r4,Strategy.r5]:
            if self.symbol not in attr:
                attr[self.symbol] = 0
     
        today = date.today()
        if Strategy.last_date2.get(self.symbol) != today:
            Strategy.last_date2[self.symbol] = today
                
            end_date = datetime.now()                                       
            start_date = end_date - timedelta(days=9)             
            start_date_str = start_date.strftime('%Y-%m-%d')
            end_date_str = (end_date + timedelta(days=1)).strftime('%Y-%m-%d')
            self.pivd = pd.DataFrame([])
 
            self.pivd = yf.download(self.symbol, period='10d', interval='1d',auto_adjust=True)
                
                
            if isinstance(self.pivd.columns, pd.MultiIndex):
                self.pivd.columns = self.pivd.columns.get_level_values(1)                               

                
            self.pivd.columns = ["Close", "High", "Low", "Open", "Volume"] 

                
            self.pivd.reset_index(inplace=True)
            self.pivd.rename(columns={"Date": "Datetime"}, inplace=True)
            self.pivd["Datetime"] = pd.to_datetime(self.pivd["Datetime"])
            self.pivd.set_index("Datetime", inplace=True)
            prev_high = self.pivd["High"].shift(1).iloc[-1]
            prev_low = self.pivd["Low"].shift(1).iloc[-1]
            prev_close = self.pivd["Close"].shift(1).iloc[-1]


            print("Pivot points",prev_high,prev_low,prev_close)       
            Strategy.piv[self.symbol] = (prev_high + prev_low + prev_close) / 3
            Strategy.r1[self.symbol] = (2 * Strategy.piv.get(self.symbol, 0)) - prev_low
            Strategy.s1[self.symbol] = (2 * Strategy.piv.get(self.symbol, 0)) - prev_high
            Strategy.r2[self.symbol] = Strategy.piv.get(self.symbol, 0) + (prev_high - prev_low)
            Strategy.s2[self.symbol] = Strategy.piv.get(self.symbol, 0) - (prev_high - prev_low)
            
            Strategy.r3[self.symbol] = 2 * Strategy.piv.get(self.symbol, 0) + (prev_high - 2 * prev_low)
            Strategy.s3[self.symbol] = 2 * Strategy.piv.get(self.symbol, 0) - (2 * prev_high - prev_low)
            Strategy.r4[self.symbol] = 3 * Strategy.piv.get(self.symbol, 0) + (prev_high - 3 * prev_low)
            Strategy.s4[self.symbol] = 3 * Strategy.piv.get(self.symbol, 0) - (3 * prev_high - prev_low)
            Strategy.r5[self.symbol] = 4 * Strategy.piv.get(self.symbol, 0) + (prev_high - 4 * prev_low)
            Strategy.s5[self.symbol] = 4 * Strategy.piv.get(self.symbol, 0) - (4 * prev_high - prev_low)




        
    def prepare_data(self):
        self.cond_7=None
        self.cond_8=None
        self.cond_9=None
        self.cond_10=None
        self.cond_11=None
        self.cond_12=None
        self.cond_13=None
        

    def resample_data(self):
  
        self.piv = self.piv.dropna(subset=['Close'])
        self.df.index = pd.to_datetime(self.df.index)                           
        self.df.rename(columns={'index': 'Datetime'}, inplace=True)
        
        self.piv = self.piv[["R5", "R4", "R3", "PP","S3","S4","S5","cc"]]
        self.piv.index.names = ['Date']
        self.df.index.names = ['Datetime']
        self.piv.sort_values("Date", inplace=True)
        self.df.sort_values("Datetime", inplace=True)
        self.df = pd.merge_asof(self.df, self.piv,left_index=True, right_index=True)
        self.df['tick']=self.symbol

        
        
    def resample_data_1(self):
        self.quote_client = QuoteClient(self.client_config)

        self.piv = pd.DataFrame()
        
        one_month_ago = datetime.now() - timedelta(days=90)
        begin_time = int(one_month_ago.timestamp() * 1000)
        self.piv = self.quote_client.get_bars_by_page(symbol=self.symbol, period=BarPeriod.WEEK, begin_time=begin_time, end_time=-1, total=10000, page_size=1000, right=QuoteRight.BR, time_interval=2, lang=None)
        self.piv['Datetime'] = pd.to_datetime(self.piv['time'], unit='ms').dt.tz_localize('UTC').dt.tz_convert('US/Eastern')
        self.piv.rename(columns={
                    'open': 'Open', 
                    'high': 'High', 
                    'low': 'Low', 
                    'close': 'Close', 
                    'volume': 'Volume'}, inplace=True)

        self.piv['PP'] = (self.piv['High'] + self.piv['Low'] + self.piv['Close']) / 3
        self.piv['R3'] = self.piv['Close'] + 1.1 * (self.piv['High'] - self.piv['Low']) / 4
        self.piv['S3'] = self.piv['Close'] - 1.1 * (self.piv['High'] - self.piv['Low']) / 4
        self.piv['R4'] = self.piv['Close'] + 1.1 * (self.piv['High'] - self.piv['Low']) / 2
        self.piv['S4'] = self.piv['Close'] - 1.1 * (self.piv['High'] - self.piv['Low']) / 2
        self.piv['R5'] = (self.piv['High'] / self.piv['Low']) * self.piv['Close']
        self.piv['S5'] = self.piv['Close'] - (self.piv['R5'] - self.piv['Close'])
        self.piv['cc'] = self.piv['Close'].pct_change()
        self.piv['PP'] = self.piv['PP'].shift(1).round(2)
        self.piv['R3'] = self.piv['R3'].shift(1).round(2)
        self.piv['S3'] = self.piv['S3'].shift(1).round(2)
        self.piv['R4'] = self.piv['R4'].shift(1).round(2)
        self.piv['S4'] = self.piv['S4'].shift(1).round(2)
        self.piv['R5'] = self.piv['R5'].shift(1).round(2)
        self.piv['S5'] = self.piv['S5'].shift(1).round(2)
        self.piv['tick']=self.symbol
        self.piv = self.piv.dropna(subset=['Close'])
        self.piv.rename(columns={'index': 'Datetime'}, inplace=True)
        
        self.piv.to_csv("piv.csv")

    def ml_data(self):

        self.df.dropna(subset=['Open', 'High', 'Low', 'Close'], inplace=True)

        
        self.features_list = []

        for i in range(5, 20, 5):
            self.col_name = 'std_' + str(i)
            self.df[self.col_name] = self.df['Close'].rolling(window=i).std()
            self.features_list.append(self.col_name) 
        for i in range(10, 30, 5):
            self.col_name = 'ma_' + str(i)
            self.df[self.col_name] = self.df['Close'].rolling(window=i).mean()
            self.features_list.append(self.col_name)
        for i in range(3, 12, 3):
            self.col_name = 'pct_' + str(i)
            self.df[self.col_name] = self.df['Close'].pct_change().rolling(i).sum()
            self.features_list.append(self.col_name)
    
        self.col_name = 'vma_4'
        self.df[self.col_name] = self.df['Volume'].rolling(4).mean()
        self.features_list.append(self.col_name)
        self.col_name = 'co'
        self.df[self.col_name] = self.df['Close'] - self.df['Open']
        self.features_list.append(self.col_name)


        self.df['upper_band'], self.df['middle_band'], self.df['lower_band'] = tab.BBANDS(self.df['Close'].values)
        self.df['macd'], self.df['macdsignal'], self.df['macdhist'] = tab.MACD(self.df['Close'].values)
        self.df['sar'] = tab.SAR(self.df['High'].values, self.df['Low'].values)
        self.features_list +=['upper_band','middle_band','lower_band','macd','sar']



        
        
        
    def svmml(self):
            
        with open(f'test1/{self.symbol}.pkl', 'rb') as file:
            saved_data = pickle.load(file)

        model = saved_data['model']




 
        ml = pd.read_csv("MLDATA.csv") 
        symbol = self.symbol
        next_val = ml.loc[ml['ticker'] == symbol, 'next'].values[0]

            
    
    def get_client_config(self,sandbox=False):
        self.client_config = TigerOpenClientConfig(sandbox_debug=sandbox)
        self.client_config.private_key = self.private_key
        self.client_config.tiger_id = '20153070'
        self.client_config.account = '50730699' 
        self.client_config.language = Language.en_US 
        self.client_config.timezone = 'US/Eastern'  
        return self.client_config
    
    def find_quantity(self):

        self.buy_quantity = int(self.buyq * 0.50)
        print("Estimated Buy Quantity :",self.buy_quantity) 
        self.sell_quantity = int(self.sellq * 0.50)
        print("Estimated sell Quantity :",self.sell_quantity)

    def update_pivot_data(self):
        today = date.today()
        csv_file = "pivot_data.csv"
        
        if os.path.exists(csv_file):
            pivot_df = pd.read_csv(csv_file)
            pivot_df["Date"] = pd.to_datetime(pivot_df["Date"]).dt.date   
            today_data = pivot_df[(pivot_df["Date"] == today) & (pivot_df["Symbol"] == self.symbol)]
            if not today_data.empty:
                Strategy.last_sup[self.symbol] = today_data.iloc[0]["Support"]
                Strategy.last_res[self.symbol] = today_data.iloc[0]["Resistance"]
                print(f"Pivot Data Retrieved for {self.symbol}: Support = {Strategy.last_sup[self.symbol]}, Resistance = {Strategy.last_res[self.symbol]}")
                return 

        Strategy.last_date2[self.symbol] = today
        if self.symbol not in Strategy.last_sup:
            Strategy.last_sup[self.symbol] = 0
            Strategy.last_res[self.symbol] = 0
            
        self.df.index = pd.to_datetime(self.df.index)
        last_available_date = self.df.index.max().date()
        previous_dates = sorted(pd.Series(self.df.index.date).unique(), reverse=True)
        self.latest_date = previous_dates[1] if len(previous_dates) > 1 else last_available_date  
        self.yesterday_df = self.df[self.df.index.date == self.latest_date]    
        if not self.yesterday_df.empty:
            Strategy.last_sup[self.symbol] = self.yesterday_df.iloc[-1]["Support"]
            Strategy.last_res[self.symbol] = self.yesterday_df.iloc[-1]["Resistance"]
            print(f"Yesterday's Support & Resistance for {self.symbol}: {Strategy.last_sup[self.symbol]}, {Strategy.last_res[self.symbol]}")

        new_data = pd.DataFrame({
            "Date": [today],
            "Symbol": [self.symbol],
            "Support": [Strategy.last_sup[self.symbol]],
            "Resistance": [Strategy.last_res[self.symbol]]
            })
        if os.path.exists(csv_file):
            pivot_df = pd.read_csv(csv_file)
            pivot_df = pd.concat([pivot_df, new_data], ignore_index=True)
        else:
            pivot_df = new_data

        pivot_df.to_csv(csv_file, index=False)                     

        print(f"Pivot Data Saved for {self.symbol}: Support = {Strategy.last_sup[self.symbol]}, Resistance = {Strategy.last_res[self.symbol]}")
    
       
        
    def get_position(self):
        self.position_action=0
        self.trade_client = TradeClient(self.client_config)
        self.pos =self.trade_client.get_positions(sec_type=SecurityType.STK, currency=Currency.ALL, market=Market.ALL, symbol=None, sub_accounts=None)
        self.transaction_dicts = [{attr: getattr(transaction, attr) for attr in vars(transaction)} for transaction in self.pos]
        self.pos = pd.DataFrame(self.transaction_dicts)
        self.position=self.pos.copy()
        
        if not self.position.empty:
            self.current_position = 1
            self.position['contract'] = self.position['contract'].astype(str).str.split('/').str[0]
            self.position=self.position[self.position['contract']== self.symbol]
            self.transaction_date=pd.DataFrame([])
            self.aa = self.trade_client.get_transactions(symbol=self.symbol, sec_type=SecurityType.STK)
            self.transaction_dicts = [{attr: getattr(transaction, attr) for attr in vars(transaction)} for transaction in self.aa]
            if not self.position.empty:
                self.op = pd.DataFrame(self.transaction_dicts).iloc[[0]]
                self.transaction_date = pd.concat([self.transaction_date,self.op])
                self.transaction_date['contract'] = self.transaction_date['contract'].astype(str).str.split('/').str[0]
                self.position = pd.merge(self.position, self.transaction_date, on="contract")
                if not self.position.empty:
                    self.position['sl']=self.position['filled_price']*(1 - 0.02)
                    self.position['tp']=self.position['filled_price']*(1 + 0.02)
                    self.position['transacted_at'] = pd.to_datetime(self.position['transacted_at'])
                    self.position['adjusted_transacted_at'] = self.position['transacted_at'].apply(adjust_transaction_date)
                    self.position_action = self.position['action'].iloc[-1]
                    self.position_quantity2 = self.position['quantity']
                    self.position_quantity=self.position_quantity2.to_string(index=False)
                    self.pnl=self.position['unrealized_pnl'].iloc[-1]
                    print(self.position_action)
                    print("PNL :",self.pnl)
            



    def compute_indicators2(self):

    



        self.df.dropna(subset=['Open', 'High', 'Low', 'Close'], inplace=True)

        self.df['5Close'] = self.df['Close'].rolling(window=5).mean()
        self.df['3Close'] = self.df['Close'].rolling(window=3).mean()
        self.df['smsignal'] = np.where((self.df['Close']>self.df['5Close']), 1, -1)
        self.fivemv = self.df['5Close'].iloc[-1] 
        self.threemv = self.df['3Close'].iloc[-1] 
        self.df['preclose'] = np.where((self.df['Close']>self.df['Close'].shift(1)), 1, -1)
        self.preclose= self.df['preclose'].iloc[-1] 


        self.adf_stat = adfuller(self.df['Close'].dropna(), maxlag=1)[0]
        self.df['adf_value'] = round(self.adf_stat, 2)
        self.adf = self.df['adf_value'].iloc[-1]
        print("adf :", self.adf) 


        self.df["csm"] = np.where(
            (self.df["Low"] < self.df["5Close"]) & (self.df["Close"] > self.df["5Close"]) & (self.df["Close"] > self.df["Open"]), -1,
            np.where((self.df["High"] > self.df["5Close"]) & (self.df["Close"] < self.df["5Close"]) & (self.df["Close"] < self.df["Open"]), 1, 0)
            )

        self.csm = self.df["csm"].iloc[-1]  
        print("csm :", self.csm)  

        self.df['rsi'] = tap.rsi(self.df['Close'], timeperiod=14)
        self.df['VWMA'] = vwma(self.df, length=20)

        ema_fast = self.df['Close'].ewm(span=12, adjust=False).mean()
        ema_slow = self.df['Close'].ewm(span=26, adjust=False).mean()

        self.df['macd'] = ema_fast - ema_slow
        self.df['macd_s'] = self.df['macd'].ewm(span=9, adjust=False).mean()
        self.df['macd_h'] = self.df['macd'] - self.df['macd_s']



        self.df['mac'] = np.where(self.df['macd']> self.df['macd_s'],1,-1)

        supertrend_df = tap.supertrend(self.df['High'], self.df['Low'], self.df['Close'], length=10, multiplier=3)
        self.df['sutrend'] = supertrend_df['SUPERT_10_3.0']        
        self.df['su_dir'] = supertrend_df['SUPERTd_10_3.0']

        self.df['Avg_vole'] = self.df['Volume'].rolling(5).mean()
        self.df['VGN'] = np.where(self.df["Volume"]>self.df['Avg_vole'],1,0)
        self.vgn = self.df["VGN"].iloc[-1]

        self.current_date = self.df.index[-1].date() 
        self.current_time = self.df.index[-1].time()


        self.df['moving_average'] = self.df['Close'].rolling(15).mean()
        self.df['moving_std_dev'] = self.df['Close'].rolling(2).std()
        self.df['upper_band'] = self.df.moving_average + self.sd*self.df.moving_std_dev
        self.df['lower_band'] = self.df.moving_average -self.sd*self.df.moving_std_dev
        self.df['long_entry'] = self.df['Close'] < self.df.lower_band
        self.df['long_exit'] = self.df['Close'] >= self.df.moving_average
        self.df['short_entry'] = self.df['Close'] > self.df.upper_band
        self.df['short_exit'] = self.df['Close'] <= self.df.moving_average


        last_date = self.df.index.max().date()
        yesterday = last_date - timedelta(days=1)
        df_yesterday = self.df[self.df.index.date == yesterday]
        self.yes_maxhigh = self.df['High'].iloc[-2]
        self.yes_minlow = self.df['Low'].iloc[-2]
        self.yes_close = self.df['Close'].iloc[-2]
        self.yes_piv = (self.yes_maxhigh + self.yes_minlow + self.yes_close)/3




        self.df['ATR'] = tab.ATR(self.df['High'], self.df['Low'], self.df['Close'], timeperiod=14)

        self.df['ADX'] = tab.ADX(self.df['High'], self.df['Low'], self.df['Close'], timeperiod=14)

        self.adx = self.df["ADX"].iloc[-1]
        print("ADX Value :", self.adx) 


        atr_multiple = 2

        self.df['recent_low'] = self.df['Low'].rolling(window=10, min_periods=1).min()
        self.df['atr_sell_signal'] = (self.df['Close'] >= self.df['recent_low'] + self.df['ATR'] * atr_multiple).astype(int)
        
        self.df['atr_sell_signal_carry'] = self.df['atr_sell_signal'].rolling(window=3, min_periods=1).max()
        
        self.atrsell = self.df["atr_sell_signal_carry"].iloc[-1]
        print("Atr sell :", self.atrsell) 

        self.df['recent_high'] = self.df['High'].rolling(window=10, min_periods=1).max()
        self.df['atr_buy_signal'] = (self.df['Close'] <= self.df['recent_high'] - self.df['ATR'] * atr_multiple).astype(int)
        
        self.df['atr_buy_signal_carry'] = self.df['atr_buy_signal'].rolling(window=3, min_periods=1).max()
        
        self.atrbuy = self.df["atr_buy_signal_carry"].iloc[-1]
        print("Atr buy :", self.atrbuy) 


        self.df['recent_vol'] = self.df['Volume'].shift(1).rolling(window=20, min_periods=1).mean()
        self.df['vol_signal'] = (self.df['Volume'] >= self.df['recent_vol'] * 1.1).astype(int)
        self.df['vol_signal_carry'] = self.df['vol_signal'].rolling(window=3, min_periods=1).max()
        self.vols = self.df["vol_signal_carry"].iloc[-1]
        print("Vol Avg :", self.vols) 



        self.rsi=self.df['rsi'].iloc[-1]
        self.vma=self.df['VWMA'].iloc[-1]                                                              
        self.macd=self.df['macd'].iloc[-1]
        self.macd_s=self.df['macd_s'].iloc[-1]
        self.macd_d=self.df['macd_h'].iloc[-1]
        self.sutrend=self.df['sutrend'].iloc[-1]
        self.sdir=self.df['su_dir'].iloc[-1]
        self.mac = self.df['mac'].iloc[-1]
        print("Trend :",self.sdir)


        self.high = self.df["High"].iloc[-1]
        self.low = self.df["Low"].iloc[-1]
        self.open = self.df["Open"].iloc[-1]
        self.vol = self.df["Volume"].iloc[-1]
        self.close = self.df["Close"].iloc[-1]
        self.midpoint = (self.high + self.low)/2


        self.df["CloseGreaOpen"] = np.where(self.df["Close"] > self.df["Open"], 1, -1)
        self.cg=self.df["CloseGreaOpen"].iloc[-1]
        print("Candle color :",self.cg)

        self.df["wick"] = np.where(
            (self.df["High"] - self.df["Close"]) > (self.df["Close"] - self.df["Low"]),-1,1)
        self.wic = self.df["wick"].iloc[-1]
        print("wick :",self.wic)



        d = abs(self.df["Close"] - self.df["Open"])

        self.df["Hammer"] = ((self.df[["Open", "Close"]].min(axis=1) - self.df["Low"] > d) & (self.df["High"] - self.df[["Open", "Close"]].max(axis=1) < d)).astype(int)
        self.df["Inv_Hammer"] = ((self.df["High"] - self.df[["Open", "Close"]].max(axis=1) > d) & (self.df[["Open", "Close"]].min(axis=1) - self.df["Low"] < d)).astype(int)

        
        self.ham = self.df["Hammer"].iloc[-1]
        self.iham = self.df["Inv_Hammer"].iloc[-1]

        self.df["upper_wick"] = self.df["High"] - self.df[["Open", "Close"]].max(axis=1)
        self.df["lower_wick"] = self.df[["Open", "Close"]].min(axis=1) - self.df["Low"]
        self.df["body"] = abs(self.df["Close"] - self.df["Open"])
        self.df["range"] = self.df["High"] - self.df["Low"]

        self.df["long_lower_wick"] = (
            ((self.df["lower_wick"] >= 2 * self.df["body"]) & (self.df["upper_wick"] <= 0.2 * self.df["body"]))
        ).astype(int)


        self.df["long_upper_wick"] = (
            ((self.df["upper_wick"] >= 2 * self.df["body"]) & (self.df["lower_wick"] <= 0.2 * self.df["body"]))
        ).astype(int)
        
        self.hang = self.df["long_lower_wick"].iloc[-1]
        self.shoot = self.df["long_upper_wick"].iloc[-1]



        self.df.index = pd.to_datetime(self.df.index)
        self.current_date = self.df.index[-1].date() 
        self.current_time = self.df.index[-1].time()

        for attr in [Strategy.last_close, Strategy.today_close,Strategy.today_open,Strategy.max_close,Strategy.min_close]:
            if self.symbol not in attr:
                attr[self.symbol] = 0
     
        today = date.today()
        if Strategy.last_date3.get(self.symbol) != today:
            Strategy.last_date3[self.symbol] = today            
            self.df.index = pd.to_datetime(self.df.index)
            last_available_date = self.df.index.max().date()
            previous_dates = sorted(pd.Series(self.df.index.date).unique(), reverse=True)  
            self.latest_date = previous_dates[1] if len(previous_dates) > 1 else last_available_date  
            self.yesterday_df = self.df[self.df.index.date == self.latest_date]
            self.df_excl_today = self.df[self.df.index.date < last_available_date]

            if not self.yesterday_df.empty:
                Strategy.yes_mean[self.symbol] = self.df_excl_today['Close'].rolling(3).mean().iloc[-1]
                Strategy.yes_open[self.symbol] = self.yesterday_df.iloc[0]['Open']
                Strategy.last_close[self.symbol] = self.yesterday_df.iloc[-1]['Close']
                Strategy.max_close[self.symbol] = np.max(self.df_excl_today['Close'].shift(14).values[-278:])*(1-0.001)
                Strategy.min_close[self.symbol] = np.min(self.df_excl_today['Close'].shift(14).values[-278:])*(1+0.001)
            today_df = self.df[self.df.index.date == last_available_date]
            if not today_df.empty:
                Strategy.today_close[self.symbol] = today_df.iloc[0]['Close'] 
                Strategy.today_open[self.symbol] = today_df.iloc[0]['Open'] 
        self.last_close_price = Strategy.last_close.get(self.symbol, 0)
        self.first_close_price=Strategy.today_close.get(self.symbol, 0)
        self.first_open_price=Strategy.today_open.get(self.symbol, 0)
        print(f"Yesterday's last close price: {self.last_close_price}")
        print(f"Today's first Open & Close price:{self.first_open_price} , {self.first_close_price}")
        self.last_20_high = Strategy.max_close.get(self.symbol, 0)
        self.last_20_low = Strategy.min_close.get(self.symbol, 0)
        self.yes_open = Strategy.yes_open.get(self.symbol, 0)
        self.yes_mean = Strategy.yes_mean.get(self.symbol, 0)
        self.today_open = Strategy.today_open.get(self.symbol, 0)
        self.today_mean = (self.yes_mean+self.close)/2
        print(f"Yes Open & Yest Mean & today Open & today Mean price  :{self.yes_open}, {self.yes_mean} , {self.today_open}, {self.today_mean} ")

        
        last_available_date = self.df.index.max().date()
        self.today_df = self.df[self.df.index.date == last_available_date]
        self.daily_open =  self.today_df['Open'].iloc[0] 
        self.daily_high =  self.today_df['High'].max() 
        self.daily_low =  self.today_df['Low'].min() 
        self.daily_close =  self.today_df['Close'].iloc[-1] 
        self.ohl_avg = ( self.daily_open +  self.daily_high +  self.daily_low) / 3 
        self.is_close_higher = np.where( self.daily_close > self.ohl_avg,1,-1)
    
        print(f"is_close_higher Status: {self.is_close_higher}")

        ml = pd.read_csv("sector_analysis_resultsus.csv") 
        symbol = self.symbol
        rows = ml.loc[ml['ETF'] == symbol, 'Sector_Signal']

        if not rows.empty: 
            next_val = rows.values[0] 
        else:                                     
            next_val =  0

        self.sec_value = next_val
        print("Sector Pred Value :", self.sec_value)

            

        current_close = self.df['Close'].iloc[-1]
        breakout_condition = (
                                        (self.first_close_price > self.yes_maxhigh) |
                                        (self.first_close_price < self.yes_minlow) |
                                        (self.first_open_price > self.yes_maxhigh) |
                                        (self.first_open_price < self.yes_minlow) 
                                        )

        self.bb = 1 if breakout_condition else 0
        print(f"BB Status: {self.bb}")


            


        self.df['positions'] =0
        self.df['SL_triggered'] = 0
        self.df['TP_triggered'] = 0
        self.df['SL_value'] = np.nan
        self.df['TP_value'] = np.nan
        self.df['price_difference']=np.nan
        self.df['entry_price'] = None
        self.df['ReverseTriggered'] = 0

        self.currentposition = 0                              
        self.sl_value = np.nan                          
        self.tp_value = np.nan                          
        
        self.df=calculate_pivots_and_ghost_levels(self.df)

        self.df=calculate_support_resistance_positions(self.df)
        
        self.df['res_sup'] = (self.df['Resistance']-self.df['Close']) / abs(self.df['Support'] - self.df['Resistance']) * 100
        self.df['sup_res'] = (self.df['Close'] - self.df['Support']) / abs(self.df['Support'] - self.df['Resistance']) * 100
        self.res_sup=self.df['res_sup'].iloc[-1]
        self.sup_res=self.df['sup_res'].iloc[-1]
        print(f"Support Status: {self.sup_res}")
        print(f"Resistance  Status: {self.res_sup}")


        self.df['RollingHigh'] = self.df['High'].rolling(window=25, min_periods=1).max()
        self.df['RollingLow'] = self.df['Low'].rolling(window=25, min_periods=1).min()


        self.df['moving_average50'] = self.df['Close'].rolling(50).mean()
        self.df['moving_average2'] = self.df['Close'].rolling(20).mean()
        self.df['moving_average1'] = self.df['Close'].rolling(10).mean()
        self.df['moving_average0'] = self.df['Close'].rolling(4).mean()
        self.df['moving_average'] = self.df['Close'].rolling(5).mean()
        self.df['moving_std_dev'] = self.df['Close'].rolling(15).std()
        self.df['upper_band'] = self.df.moving_average + 2*self.df.moving_std_dev
        self.df['lower_band'] = self.df.moving_average - 2*self.df.moving_std_dev

   
        self.upper=self.df['upper_band'].iloc[-1]
        self.lower=self.df['lower_band'].iloc[-1]                                                              
        self.median=self.df['moving_average'].iloc[-1]
        self.median0=self.df['moving_average0'].iloc[-1]
        self.median1=self.df['moving_average1'].iloc[-1]
        self.median2=self.df['moving_average2'].iloc[-1]
        self.median3=self.df['moving_average50'].iloc[-1]

        self.df['High_Pivot2'] = self.df['High'][1:-1].rolling(window=20 , min_periods=1).max()
        self.df['Low_Pivot2'] = self.df['Low'][1:-1].rolling(window=20, min_periods=1).min()
        
        self.df['HPivot'] = np.where(
          self.df['High'] == self.df['High_Pivot2'], self.df['High'], np.nan
      )
        self.df['LPivot'] = np.where(
          self.df['Low'] == self.df['Low_Pivot2'], self.df['Low'], np.nan
      )
        
        def classify_meter(row):
            if pd.notna(row['HPivot']) and pd.isna(row['LPivot']):
                return 'High'
            elif pd.notna(row['LPivot']) and pd.isna(row['HPivot']):
                return 'Low'
            

        self.df['mv10'] = self.df['Close'].rolling(10).mean()

        self.df['Meter'] = self.df.apply(classify_meter, axis=1)
        self.df['Meter'] = self.df['Meter'].fillna(method='ffill')
      
        self.df['Resistance2'] = self.df['HPivot'].ffill()
        self.df['Support2'] = self.df['LPivot'].ffill()
        
        self.df['res_sup2'] = (self.df['Resistance2']-self.df['Close']) / abs(self.df['Support2'] - self.df['Resistance2']) * 100
        self.df['sup_res2'] = (self.df['Close'] - self.df['Support2']) / abs(self.df['Support2'] - self.df['Resistance2']) * 100

        print("Resistancetosup value :",self.df['Resistance2'].iloc[-1])
        print("suptores value:",self.df['Support2'].iloc[-1])

            


        self.rs3 = self.df['res_sup2'].iloc[-1]
        print("Resistancetosup :",self.rs3)
        self.sp3 = self.df['sup_res2'].iloc[-1]
        print("suptores:",self.sp3)

        

        self.df['RSI'] = ta.momentum.rsi(close=self.df['Close'], window=14)
        self.df['MACD'] = ta.trend.macd_diff(close=self.df['Close'])

        self.rsi = self.df['RSI'].iloc[-1]
        print("rsi:",self.rsi)

        self.met = self.df['Meter'].iloc[-1]
        print("Meter:",self.met)



        self.df['long_entry'] = ((self.df['Meter']=='Low') & ~ (self.df['sup_res2'] > 50) & (self.df['RSI'] < 45) & (self.df['Close'] > self.df['mv10']) & (self.df['vol_signal_carry']==1)) 
        self.df['long_exit'] = self.df['sup_res2'] > 80

        
        self.df['positions_long'] = np.nan
        self.df.loc[self.df.long_entry, 'positions_long'] = 1
        self.df.loc[self.df.long_exit, 'positions_long'] = 0
        self.df.positions_long = self.df.positions_long.fillna(method='ffill')

        self.df['short_entry'] = ((self.df['Meter']=='High') & ~ (self.df['res_sup2'] > 50)  & (self.df['RSI'] > 39) & (self.df['Close'] < self.df['mv10']) & (self.df['vol_signal_carry']==1)) 
        self.df['short_exit'] = self.df['res_sup2'] > 80
        self.df['positions_short'] = np.nan
        self.df.loc[self.df.short_entry, 'positions_short'] = -1
        self.df.loc[self.df.short_exit, 'positions_short'] = 0
        self.df.positions_short = self.df.positions_short.fillna(method='ffill')
        self.df['Signal'] = self.df.positions_long + self.df.positions_short


        print("Today Signal for Trade : ", self.df['Signal'].iloc[-1] )
        self.sig = self.df['Signal'].iloc[-1]

        s = self.df['Signal']

        last_val = s.iloc[-1]

        mask = (s != last_val).cumsum()
        trimmed = s[mask != mask.iloc[-1]]

        self.last_non_zero = trimmed[trimmed != 0].iloc[-1]

        print("Previous position : ", self.last_non_zero )





        pivot_timeframe = "Daily" 

        timeframe_map = {
            "Daily": "1D",
            "Weekly": "1W",
            "Monthly": "1M"
            }

        df_pivots = self.df.resample(timeframe_map[pivot_timeframe]).agg({
            "Open":  "first",             
            "High": "max",
            "Low": "min",
            "Close": "last"
            })                                         

        df_pivots = df_pivots.dropna(subset=['Close'])
        
        if pivot_timeframe != "Daily":
            df_pivots = df_pivots.shift(1).fillna(method="ffill")

        
        df_pivots['SMA50']  = df_pivots['Close'].rolling(window=50).mean()
        df_pivots['SMA100'] = df_pivots['Close'].rolling(window=100).mean()


        def resample_sma(df, rule, sma_fast, sma_slow):
            """Resample OHLC and compute two SMAs."""
            out = df.resample(rule).agg({
                "Open":  "first",
                "High":  "max",
                "Low":   "min",
                "Close": "last"
                }).ffill().dropna(subset=['Close'])
            out[f'SMA{sma_fast}']  = out['Close'].rolling(window=sma_fast).mean()
            out[f'SMA{sma_slow}']  = out['Close'].rolling(window=sma_slow).mean()
            out['SMAW_Cross'] = np.where(
                out[f'SMA{sma_fast}'] > out[f'SMA{sma_slow}'],  1,
                np.where(
                    out[f'SMA{sma_fast}'] < out[f'SMA{sma_slow}'], -1, 0
                    )
                )
            return out
        
        df_weekly = resample_sma(self.df, "1W", 25, 50)
        df_weekly = df_weekly.shift(1).ffill()                                           
        
        self.smaw25 = df_weekly['SMA25'].iloc[-1]
        self.smaw50 = df_weekly['SMA50'].iloc[-1]
        self.smawcross = df_weekly['SMAW_Cross'].iloc[-1]              
        
        


        self.df["Pivot"] = Strategy.piv.get(self.symbol, 0)
        self.df["R1"] = Strategy.r1.get(self.symbol, 0)
        self.df["S1"] = Strategy.s1.get(self.symbol, 0)
        self.df["R2"] = Strategy.r2.get(self.symbol, 0)
        self.df["S2"] = Strategy.s2.get(self.symbol, 0)






        buy_signal = (self.df["Close"] > self.df["Pivot"]) & (self.df["Close"] < self.df["R1"])
        sell_signal = (self.df["Close"] < self.df["Pivot"]) & (self.df["Close"] > self.df["S1"])


        self.df["Piv_Signal"] = np.select(
            [buy_signal, sell_signal],
            [1, -1],                          
            default=0           
            )
   





             





        


        
        
        self.piv = self.df['Pivot'].iloc[-1]
        self.r1 = self.df['R1'].iloc[-1]        
        self.r2 = self.df['R2'].iloc[-1]
        self.s1 = self.df['S1'].iloc[-1]
        self.s2 = self.df['S2'].iloc[-1]


        self.optpo = self.load_opt_position_pickle()
        self.psig = self.df['Piv_Signal'].iloc[-1]
        self.gp = self.df['GPosition'].iloc[-1]
        print("gpos :", self.gp)
        self.pp = self.df['SRPosition'].iloc[-1]
        print("ppos :", self.pp)
        print("Indicator signal :", self.currentposition)        
        self.intsignal = self.df['positions'].iloc[-1]
        print("New signal :", self.intsignal)
        self.close = self.df['Close'].iloc[-1]
        print("Close :",self.close)
        self.rs = self.df['Resistance'].iloc[-1]
        print("Resistance :",self.rs)
        self.sp = self.df['Support'].iloc[-1]
        print("Support :",self.sp)
        self.sm1=self.df['smsignal'].iloc[-1]
        print("sm result1 :",self.sm1)
        print("current time  :",self.current_time)
        print("Current position :",self.current_position)
        print("Option position :",self.optpo)
        self.atr=self.df['ATR'].iloc[-1]
        print("ATR :",self.atr)




        self.hp = self.df['High_Pivot'].iloc[-1]
        self.lp = self.df['Low_Pivot'].iloc[-1]

        dfneg = pd.read_csv("negative_news.csv")
        if not dfneg.empty:  
            self.neg = 1
            dfneg["Published Time (NYT)"] = pd.to_datetime(dfneg["Published Time (NYT)"])
            df_sorted = dfneg.sort_values(by="Published Time (NYT)", ascending=False)
            latest_headline = df_sorted.iloc[0]["Headline"]
            self.score = df_sorted.iloc[0]["Sentiment Score"]
            print(f"Latest Headline & Score: {latest_headline}, {self.score}")
        else:
            self.neg = 0
            self.score = 0  
        print(f"neg = {self.neg}, score ={self.score}")   


        self.newdata = {
            "Symbol":[self.symbol],
            "Date": [self.current_date],
            "CurrentTime": [self.current_time],
            "Gpos":[self.gp],
            "Ppos":[self.pp],
            "smacross":[self.smacross],
            "sma50":[self.sma50],
            "sma100":[self.sma100],
            "res_sup":[self.res_sup],
            "sup_res":[self.sup_res],
            "res_sup2":[self.rs3],
            "sup_res2":[self.sp3],
            "upper":[self.upper],
            "lower":[self.lower],
            "median":[self.median],
            "Close":[self.close],
            "ATRbuy": [self.atrbuy],
            "ATRsell": [self.atrsell],
            "RSI":[self.rsi],
            "VMA":[self.vma],
            "VGN":[self.vgn],
            "macd":[self.macd],
            "macd_s":[self.macd_s],
            "macd_d":[self.macd_d],
            "adx":[self.adx],
            "MAC":[self.mac],
            "sutrend":[self.sutrend],
            "su_dir":[self.sdir],
            "SMSignal": [self.sm1],
            "Piv":[self.piv],
            "S1":[self.s1],
            "S2":[self.s2],
            "R1":[self.r1],   
            "R2": [self.r2],
            "PSIG": [self.psig],
            "CSM": [self.csm],
            "Color": [self.cg],
            "Wick": [self.wic],
            "ATR": [self.atr],
            "NEG": [self.neg],
            "Shoot": [self.shoot],
            "Hang": [self.hang],
            "HAM": [self.ham],
            "IHAM": [self.iham],
            "Score": [self.score],
            "Close":[self.close],
            "High":[self.high],
            "Low":[self.low],
            "Open":[self.open],
            "Volume":[self.vol],
            "Supp":[self.sp],
            "Res":[self.rs],
            "CurrentPosition": [self.current_position]
            }

        self.output_df = pd.DataFrame(self.newdata)
        csv_file_path = f"live1/{self.symbol}_output_data_{self.current_date}.csv"                          
        try:
            self.output_df.to_csv(csv_file_path, mode='a', header=not pd.io.common.file_exists(csv_file_path), index=False)
        except Exception as e:
            print(f"Error while writing to CSV: {e}")

        self.calc_df = pd.read_csv(csv_file_path)
        self.calc_df = self.calc_df.copy() 
        self.calc_df = calc(self.calc_df)

        self.dd = get_recent_ppos_group(self.calc_df)
        self.dd = trend_average_and_direction_dynamic(self.dd,n=5)     
        self.ma = self.dd['trend'].iloc[-1]
        self.calc_df.loc[self.calc_df.index[-1], 'MA'] = self.ma
        print("MA :",self.ma)



        self.dd = calculate_vwap(self.dd)
        self.vwap = self.dd["VWAP"].iloc[-1]
        self.vg= self.dd["VG"].iloc[-1]
        self.calc_df.loc[self.calc_df.index[-1], 'VWAP'] = self.vwap
        self.calc_df.loc[self.calc_df.index[-1], 'VG'] = self.vg
        print("VWAP :",self.vwap)
        print("VWAP :",self.vg)

        print("S1 :",self.s1)
        print("S2 :",self.s2)
        print("Close :",self.close)
        print("R1 :",self.r1)
        print("R2 :",self.r2)
        print("Piv :",self.piv)
        print("High :",self.high)
        print("Low :",self.low)
        print(len(self.dd))


        self.nota =(
             ((abs(self.close-self.s1)/self.s1)<=0.003) |
             ((abs(self.close-self.piv)/self.piv)<=0.003) | 
             ((abs(self.close-self.r1)/self.r1)<=0.003)).astype(int)




        
        print("Diff with S1:", abs(self.close - self.s1) / self.s1)
        print("Diff with Pivot:", abs(self.close - self.piv) / self.piv)
        print("Diff with R1:", abs(self.close - self.r1) / self.r1)
        
        self.rrange = (self.r2 - self.r1)
        self.srange = (self.s1 - self.s2)

        
        self.r1prog = (self.close -self.r2) / self.rrange
        self.s1prog  = (self.close - self.s2) / self.srange
        print("S1 Range:", self.s1prog)
        print("R1 Range:", self.r1prog)
        
        
            
        self.calc_df.loc[self.calc_df.index[-1], 'nota'] = self.nota


        
        print("NOTA :",self.nota)



        buf_low = self.low *0.001
        buf_high =self.high *0.001
        
        condition = (
            (self.low < self.piv < self.high) |
            (self.low < self.s1 < self.high) |
            (self.low < self.s2 < self.high) |
            (self.low < self.r1 < self.high) |
            (self.low < self.r2 < self.high)
                )


        self.con = int(condition)
        print("Range :",self.con)
        self.calc_df.loc[self.calc_df.index[-1], 'rang'] = self.con
        

        self.max_high = self.dd["High"].iloc[:-1].max()  
        self.min_low = self.dd["Low"].iloc[:-1].min()
        
        if self.low > self.min_low:
            self.prelow = 1
        else:
            self.prelow = 0
        
        if self.high < self.max_high:
            self.prehigh = -1
        else:
            self.prehigh = 0
            
        self.calc_df.loc[self.calc_df.index[-1], "prehigh"] = self.prehigh
        self.calc_df.loc[self.calc_df.index[-1], "prelow"] = self.prelow


        if 'fclose' not in self.calc_df.columns:
            self.calc_df['fclose'] = np.nan

        self.calc_df.loc[self.calc_df['Ppos'] == 1, 'fclose'] = (
            self.calc_df[self.calc_df['Ppos'] == 1]
            .groupby((self.calc_df['Ppos'] != self.calc_df['Ppos'].shift()).cumsum())['Supp']
            .transform('first')
            )

        self.calc_df.loc[self.calc_df['Ppos'] == -1, 'fclose'] = (
            self.calc_df[self.calc_df['Ppos'] == -1]
            .groupby((self.calc_df['Ppos'] != self.calc_df['Ppos'].shift()).cumsum())['Res']
            .transform('first')
            ) 
  

        self.calc_df['rcond'] = np.where((self.calc_df['pos'] == 1) & (self.calc_df['Close'] <= self.calc_df['fclose']), -1,\
                                         np.where((self.calc_df['pos'] == -1) & (self.calc_df['Close'] >= self.calc_df['fclose']), 1, 0))


        
        if 'fhighorlow' not in self.calc_df.columns:
            self.calc_df['fhighorlow'] = np.nan

        self.calc_df.loc[self.calc_df['Ppos'] == 1, 'fhighorlow'] = (
            self.calc_df[self.calc_df['Ppos'] == 1]
            .groupby((self.calc_df['Ppos'] != self.calc_df['pos'].shift()).cumsum())['Low']
            .transform(lambda x: x.shift().min()) 
            )

        self.calc_df.loc[self.calc_df['Ppos'] == -1, 'fhighorlow'] = (
            self.calc_df[self.calc_df['Ppos'] == -1]
            .groupby((self.calc_df['Ppos'] != self.calc_df['Ppos'].shift()).cumsum())['High']
            .transform(lambda x: x.shift().max()) 
            ) 

        self.fhorl=self.calc_df['fhighorlow'].iloc[-1]

        


        self.volm = round(self.dd['Volume'].iloc[:-1].mean(), 2)
        self.max_close = round(self.dd['Close'].iloc[:-1].max(), 2)
        self.min_close = round(self.dd['Close'].iloc[:-1].min(), 2)
        self.min_low = round(self.calc_df['Low'].iloc[:-1].min(), 2)
        self.max_high = round(self.calc_df['High'].iloc[:-1].max(), 2)
        self.curr_close = round(self.close, 2)



        self.calc_df.loc[self.calc_df.index[-1], 'volm'] = self.volm

        self.mr = np.where(
            (self.curr_close >= self.max_high), 1,
            np.where((self.curr_close <= self.min_low), -1, 0)
            )

        self.calc_df.loc[self.calc_df.index[-1], 'mr'] = self.mr



        print("mr:", self.mr)
        print("Pre High :",self.prehigh)
        print("Pre Low :",self.prelow)



        self.newrev = np.where(
            (self.curr_close < self.min_low), -1,
            np.where((self.curr_close > self.max_high), 1, 0)
            )

        self.calc_df.loc[self.calc_df.index[-1], 'newrev'] = self.newrev
        print("New rev:", self.newrev)



        
        self.imr = np.where(
            (self.curr_close >= self.max_close), 1,
            np.where((self.curr_close <= self.min_close), -1, 0)
            )

        self.calc_df.loc[self.calc_df.index[-1], 'imr'] = self.imr

        print("imr:", self.imr)


        
        self.df['progression_from_R1_to_R2'] = (self.df['Close'] - self.df['R1']) / abs(self.df['R1'] - self.df['R2']) * 100
        self.df['progression_from_S2_to_S1'] = (self.df['Close'] - self.df['S2']) / abs(self.df['S1'] - self.df['S2']) * 100
        self.df['progression_from_P_to_R1'] = (self.df['Close'] - self.df['Pivot']) / abs(self.df['R1'] - self.df['Pivot']) * 100
        self.df['progression_from_S1_to_P'] = (self.df['Close'] - self.df['S1']) / abs(self.df['Pivot'] - self.df['S1']) * 100
        self.df['progression_from_S_to_R'] = (self.df['Close'] - self.df['Support']) / abs(self.df['Support'] - self.df['Resistance']) * 100
        self.df['progression_from_GS_to_R'] = (self.df['Close'] - self.df['Pivot_Low']) / abs(self.df['Pivot_Low'] - self.df['Pivot_High']) * 100

        
        self.df['progression_from_S1_to_S2'] = (self.df['S1']-self.df['Close']) / abs(self.df['S1'] - self.df['S2']) * 100
        self.df['progression_from_R1_to_P'] = (self.df['R1'] - self.df['Close']) / abs(self.df['Pivot'] - self.df['R1']) * 100
        self.df['progression_from_R2_to_R1'] = (self.df['R2'] - self.df['Close']) / abs(self.df['R1'] - self.df['R2']) * 100
        self.df['progression_from_P_to_S1'] = (self.df['Pivot'] - self.df['Close']) / abs(self.df['S1'] - self.df['Pivot']) * 100
        self.df['progression_from_R_to_S'] = abs(self.df['Close'] - self.df['Resistance']) / abs(self.df['Support'] - self.df['Resistance']) * 100
        self.df['progression_from_GR_to_S'] = abs(self.df['Close'] - self.df['Pivot_High']) / abs(self.df['Pivot_Low'] - self.df['Pivot_High']) * 100

        
        self.df['sixb'] = (
            ((self.df['Close'] < self.df['R2']) & (self.df['Close'] > self.df['R1']) &
             (self.df['progression_from_R1_to_R2'] > 20)) |
            ((self.df['Close'] < self.df['R1']) & (self.df['Close'] > self.df['Pivot']) &
             (self.df['progression_from_P_to_R1'] > 20)) |
            ((self.df['Close'] > self.df['S1']) & (self.df['Close'] < self.df['Pivot']) &
             (self.df['progression_from_S1_to_P'] > 20)) |
            ((self.df['Close'] > self.df['S2']) & (self.df['Close'] < self.df['S1']) &
             (self.df['progression_from_S2_to_S1'] > 20))
            ).astype(int)
        
        self.df['sixs'] = (
             ((self.df['Close'] > self.df['S2']) & (self.df['Close'] < self.df['S1']) &
             (self.df['progression_from_S1_to_S2'] > 25)) |
            ((self.df['Close'] > self.df['S1']) & (self.df['Close'] < self.df['Pivot']) &
             (self.df['progression_from_P_to_S1'] > 25)) |
            ((self.df['Close'] < self.df['R1']) & (self.df['Close'] > self.df['Pivot']) &
             (self.df['progression_from_R1_to_P'] > 25)) |
            ((self.df['Close'] < self.df['R2']) & (self.df['Close'] > self.df['R1']) &
             (self.df['progression_from_R2_to_R1'] > 25))
            ).astype(int)


        
        self.sixs=self.df['sixs'].iloc[-1]
        self.sixb=self.df['sixb'].iloc[-1]
        
        self.R2toR1=self.df['progression_from_R2_to_R1'].iloc[-1]
        self.R1toR2=self.df['progression_from_R1_to_R2'].iloc[-1]
        self.R1toP=self.df['progression_from_R1_to_P'].iloc[-1]
        self.PtoR1=self.df['progression_from_P_to_R1'].iloc[-1]
        self.PtoS1=self.df['progression_from_P_to_S1'].iloc[-1]
        self.S1toP=self.df['progression_from_S1_to_P'].iloc[-1]
        self.S1toS2=self.df['progression_from_S1_to_S2'].iloc[-1]
        self.S2toS1=self.df['progression_from_S2_to_S1'].iloc[-1]
        self.StoR=self.df['progression_from_S_to_R'].iloc[-1]
        self.RtoS=self.df['progression_from_R_to_S'].iloc[-1]
        self.GStoR=self.df['progression_from_GS_to_R'].iloc[-1]
        self.GRtoS=self.df['progression_from_GR_to_S'].iloc[-1]


        
        self.calc_df.loc[self.calc_df.index[-1], 'sixs'] =  self.sixs
        self.calc_df.loc[self.calc_df.index[-1], 'sixb'] =  self.sixb
        
        self.calc_df.loc[self.calc_df.index[-1], 'R2toR1'] =  self.R2toR1
        self.calc_df.loc[self.calc_df.index[-1], 'R1toR2'] =  self.R1toR2
        self.calc_df.loc[self.calc_df.index[-1], 'R1toP'] =  self.R1toP
        self.calc_df.loc[self.calc_df.index[-1], 'PtoR1'] =  self.PtoR1
        self.calc_df.loc[self.calc_df.index[-1], 'PtoS1'] =  self.PtoS1
        self.calc_df.loc[self.calc_df.index[-1], 'S1toP'] =  self.S1toP
        self.calc_df.loc[self.calc_df.index[-1], 'S1toS2'] =  self.S1toS2
        self.calc_df.loc[self.calc_df.index[-1], 'S2toS1'] =  self.S2toS1
        self.calc_df.loc[self.calc_df.index[-1], 'StoR'] =  self.StoR
        self.calc_df.loc[self.calc_df.index[-1], 'RtoS'] =  self.RtoS
        self.calc_df.loc[self.calc_df.index[-1], 'GStoR'] =  self.GStoR
        self.calc_df.loc[self.calc_df.index[-1], 'GRtoS'] =  self.GRtoS



      




            






        
        












        
        

        if 'revcheck' not in self.calc_df.columns:
            self.calc_df['revcheck'] = np.nan

        self.calc_df.loc[self.calc_df['Ppos'] == 1, 'revcheck'] = (
            self.calc_df[self.calc_df['Ppos'] == 1]
            .groupby((self.calc_df['Ppos'] != self.calc_df['Ppos'].shift()).cumsum())['Low']
            .transform(lambda x: x.shift().min()) 
            )

        self.calc_df.loc[self.calc_df['Ppos'] == -1, 'revcheck'] = (
            self.calc_df[self.calc_df['Ppos'] == -1]
            .groupby((self.calc_df['Ppos'] != self.calc_df['Ppos'].shift()).cumsum())['High']
            .transform(lambda x: x.shift().max()) 
            ) 

        self.calc_df['revr'] = np.where((self.calc_df['Ppos'] == 1) & (self.calc_df['Close'] < self.calc_df['revcheck']), -1,
                              np.where((self.calc_df['Ppos'] == -1) & (self.calc_df['Close'] > self.calc_df['revcheck']), 1, 0))
        
       
        if "revrs" not in self.calc_df.columns:
            self.calc_df["revrs"] = 0  
         
           
        self.calc_df.loc[self.calc_df.index[-1], 'revrs'] = self.calc_df['revr'].iloc[-1]
        self.revr = self.calc_df['revr'].iloc[-1]
        self.revr2 = self.calc_df['revr'].iloc[-1]

        
        print("revr :", self.revr)

        self.last_two_rever = self.calc_df['revrs'].iloc[-2:]

        if (self.last_two_rever == 1).all(): 
            self.revr = 1 
            print("Reverse result:",self.revr)
        elif (self.last_two_rever == -1).all(): 
            self.revr = -1 
            print("Reverse result:",self.revr)
        else:
            self.revr = 0 











        self.calc_df["CurrentTime"] = pd.to_datetime(self.calc_df["CurrentTime"], format="%H:%M:%S").dt.time


        self.ctime=self.calc_df["CurrentTime"].iloc[-1]
        print("ctime:",self.ctime)
        self.compt=pd.to_datetime("10:15:00", format="%H:%M:%S").time()
        self.gtime=pd.to_datetime("11:00:00", format="%H:%M:%S").time()




            

   
        


        threshold = 0.10

        self.calc_df["Doji"] = (
            ((abs(self.calc_df["Open"] - self.calc_df["Close"]) / (self.calc_df["High"] - self.calc_df["Low"]))
             .where(self.calc_df["High"] != self.calc_df["Low"], False) < threshold)
            .astype(int)
            )
      
        self.doj= self.calc_df["Doji"].iloc[-1]  
        print("doj :", self.doj)

        body = (self.calc_df['Close'] - self.calc_df['Open']).abs()
        total_range = self.calc_df['High'] - self.calc_df['Low']
        upper_wick = self.calc_df['High'] - self.calc_df[['Open', 'Close']].max(axis=1)
        lower_wick = self.calc_df[['Open', 'Close']].min(axis=1) - self.calc_df['Low']

        self.calc_df['Doji'] = ((body / total_range < 0.1) & (total_range > 0)).astype(int)
        
        self.calc_df['LongLeggedDoji'] = (
            (body / total_range < 0.1) &
            (upper_wick / total_range > 0.3) &
            (lower_wick / total_range > 0.3)
            ).astype(int)
        
        self.calc_df['SpinningTop'] = (
            (body / total_range < 0.3) &
            (upper_wick / total_range > 0.3) &
            (lower_wick / total_range > 0.3) &
            (body / total_range > 0.1)
            ).astype(int)
        
        self.calc_df['InsideBar'] = (
            (self.calc_df['High'] < self.calc_df['High'].shift(1)) &
            (self.calc_df['Low'] > self.calc_df['Low'].shift(1))
            ).astype(int)
        
        self.calc_df['Hammer'] = (
            (body / total_range < 0.3) &
            (lower_wick / body > 2.0) &
            (upper_wick / total_range < 0.3)
            ).astype(int)
        
        self.calc_df['InvertedHammer'] = (
            (body / total_range < 0.3) &
            (upper_wick / body > 2.0) &
            (lower_wick / total_range < 0.3)
            ).astype(int)
        
        self.calc_df['AvoidCandle'] = (
            self.calc_df[['Doji', 'LongLeggedDoji', 'SpinningTop', 'InsideBar', 'InvertedHammer']].sum(axis=1) > 0
            ).astype(int)
        

        self.avoid = self.calc_df['AvoidCandle'].iloc[-1]


        self.calc_df["High_GT_Prev"] = (self.calc_df["High"] > self.calc_df["High"].shift(1)).astype(int)
        self.hh = self.calc_df['High_GT_Prev'].iloc[-1]
        print("HH:", self.hh)
        self.calc_df["Low_GT_Prev"] = (self.calc_df["Low"] < self.calc_df["Low"].shift(1)).astype(int)
        self.ll = self.calc_df['Low_GT_Prev'].iloc[-1]
        print("LL:", self.ll)




        self.calc_df = self.calc_df.sort_values(by=["Date","CurrentTime"]).reset_index(drop=True)

        df_valid = self.calc_df.groupby(['Ppos', 'fclose'], sort=False)

        earliest_group_key = None
        earliest_index = -1

        for key, group in df_valid:
            first_row_index = group.index[0]
            if first_row_index > earliest_index:
                earliest_index = first_row_index
                earliest_group_key = key
        if earliest_group_key is not None:
            first_group_df = df_valid.get_group(earliest_group_key)
    
            if not first_group_df.empty :
                first_3 = first_group_df

                firstopen=first_3['Open'].iloc[0]
                firstlow=first_3['Low'].iloc[0]
                firsthigh=first_3['High'].iloc[0]
                lastclose=first_3['Close'].iloc[-1]

                percent_moves_sum = (((lastclose - firstopen) / firstopen) * 100)
                percent_moves_high = (((lastclose - firsthigh) / firsthigh) * 100)
                percent_moves_low = (((lastclose - firstlow) / firstlow) * 100)
                print(f"Open: {firstopen}, High: {firsthigh}, Low: {firstlow}, Close: {lastclose}")
                print(f"Percent Move (Sum): {percent_moves_sum:.2f}%")
                print(f"Percent Move (High): {percent_moves_high:.2f}%")
                print(f"Percent Move (Low): {percent_moves_low:.2f}%")

                if self.atr > 1:
                    if percent_moves_sum > 1.9 or percent_moves_low > 1.9 :
                        self.lar = 1
                    elif percent_moves_sum < -1.9 or percent_moves_high < -1.9 :
                        self.lar = -1
                    else:
                        self.lar = 0
                elif self.atr < 1:
                    if percent_moves_sum > 4.2 or percent_moves_low > 4.2 :
                        self.lar = 1
                    elif percent_moves_sum < -4.2 or percent_moves_high < -4.2 :
                        self.lar = -1
                    else:
                        self.lar = 0
                print("lar :", self.lar)

    

        self.calc_df.loc[self.calc_df.index[-1], 'lar'] = self.lar


        mrg_close = self.calc_df["Open"].iloc[0]
        self.gappercent= (((mrg_close-self.last_close_price)/self.last_close_price)*100)
        print(mrg_close,self.last_close_price)
        
        if self.gappercent > 1.5:
            self.gap=1
        elif self.gappercent < -1.6:
            self.gap=-1
        else:
            self.gap =0
        print("Gap Up :", self.gap)  
        print("Gap % :", self.gappercent) 

        self.calc_df.loc[self.calc_df.index[-1], 'gap'] = self.gap   



        self.mrg_open = self.calc_df["Open"].iloc[-1]
        self.maxhigh = self.calc_df["High"].max()
        self.minlow = self.calc_df["Low"].min()
        self.cur_close = self.calc_df["Close"].iloc[-1]
        self.maxopen = self.calc_df["Open"].max()
        self.maxopentocur= (((self.cur_close-self.maxopen)/self.maxopen)*100)
        self.mrntocur= (((self.cur_close-self.mrg_open)/self.mrg_open)*100)
        self.moveshigh = (((self.cur_close - self.maxhigh) / self.maxhigh) * 100)
        self.moveslow = (((self.cur_close - self.minlow) / self.minlow) * 100)
        print(f"Open: {self.mrg_open}, High: {self.maxhigh}, Low: {self.minlow}, Close: {self.cur_close}")
        print(f"Percent Move (Sum): {self.mrntocur:.2f}%")
        print(f"Percent Move (High): {self.moveshigh:.2f}%")
        print(f"Percent Move (Low): {self.moveslow:.2f}%")
        print(f"ATR: {self.atr:.2f}%")
        self.sigdrop = 1 if self.maxopentocur < -1.5 else 0

        
        if self.atr > 1:
            if self.mrntocur > 2 or self.moveslow > 2 :
                self.cur=1
            elif self.mrntocur < -2 or self.moveshigh < -2 :
                self.cur=-1
            else:
                self.cur = 0
        elif self.atr < 1:
            if self.mrntocur > 1.5 or self.moveslow > 1.5:
                self.cur=1
            elif self.mrntocur < -1.5 or self.moveshigh < -1.5 :
                self.cur=-1
            else:
                self.cur = 0

        print("Cur :", self.cur)  
                 
        self.calc_df.loc[self.calc_df.index[-1], 'cur'] = self.cur 

        if (self.calc_df['cur'] == 1).any():
            self.mor = 1
        elif (self.calc_df['cur'] == -1).any():
            self.mor = -1
        else:
            self.mor = 0



        last_open = self.calc_df["Open"].iloc[-1]
        last_close = self.calc_df["Close"].iloc[-1]
        percent_moves_high = (((last_close - last_open) / last_open) * 100)
        print(last_open,last_close)


        if self.atr > 1:
            if percent_moves_high > 1:
                self.lr = 1
            elif percent_moves_high < -1:
                self.lr = -1
            else:
                self.lr=0
        elif self.atr < 1:
            if percent_moves_high > 0.8:
                self.lr = 1
            elif percent_moves_high < -0.8:
                self.lr = -1
            else:
                self.lr=0

        print("lr :", self.lr)
        self.calc_df.loc[self.calc_df.index[-1], 'lr'] = self.lr
        
        

     

        self.calc_df = detect_uptrend_retest(self.calc_df)

        
        buffer = self.calc_df['Close'] * 0.002               

        self.calc_df['touched_R1'] = ((self.calc_df['High'] + buffer >= self.calc_df['R1']) & (self.calc_df['Low'] - buffer <= self.calc_df['R1'])).astype(int)
        self.calc_df['touched_P'] = ((self.calc_df['High'] + buffer >= self.calc_df['Piv']) & (self.calc_df['Low'] - buffer <= self.calc_df['Piv'])).astype(int)
        self.calc_df['touched_S1'] = ((self.calc_df['High'] + buffer >= self.calc_df['S1']) & (self.calc_df['Low'] - buffer <= self.calc_df['S1'])).astype(int)
        self.calc_df['touched_S2'] = ((self.calc_df['High'] + buffer >= self.calc_df['S2']) & (self.calc_df['Low'] - buffer <= self.calc_df['S2'])).astype(int)
        self.calc_df['touched_R2'] = ((self.calc_df['High'] + buffer >= self.calc_df['R2']) & (self.calc_df['Low'] - buffer <= self.calc_df['R2'])).astype(int)
        
        self.calc_df['touched_R2'] = self.calc_df['touched_R2'].replace(0, np.nan).ffill().fillna(0).astype(int)
        self.calc_df['touched_R1'] = self.calc_df['touched_R1'].replace(0, np.nan).ffill().fillna(0).astype(int)
        self.calc_df['touched_P'] = self.calc_df['touched_P'].replace(0, np.nan).ffill().fillna(0).astype(int)
        self.calc_df['touched_S1'] = self.calc_df['touched_S1'].replace(0, np.nan).ffill().fillna(0).astype(int)
        self.calc_df['touched_S2'] = self.calc_df['touched_S2'].replace(0, np.nan).ffill().fillna(0).astype(int)
        
        sranges = [
            (self.calc_df['Close'] > self.calc_df['R2'], 'AboveR2'),
            ((self.calc_df['Close'] >= self.calc_df['R1']) & (self.calc_df['Close'] < self.calc_df['R2']), 'R2toR1'),
            ((self.calc_df['Close'] >= self.calc_df['Piv']) & (self.calc_df['Close'] < self.calc_df['R1']), 'R1toP'),
            ((self.calc_df['Close'] >= self.calc_df['S1']) & (self.calc_df['Close'] < self.calc_df['Piv']), 'PtoS1'),
            ((self.calc_df['Close'] >= self.calc_df['S2']) & (self.calc_df['Close'] < self.calc_df['S1']), 'S1toS2'),
            (self.calc_df['Close'] < self.calc_df['S2'], 'BelowS2')
            ]
        
        conditions, choices = zip(*sranges)
        self.calc_df['sclose_range'] = np.array(np.select(conditions, choices, default=None), dtype=object)


        self.sninety_range = self.calc_df['sclose_range'].iloc[-1]

               
        if self.sninety_range in self.calc_df.columns:
            self.slast_val = self.calc_df[self.sninety_range].iloc[-1]
            self.sninety = 1 if self.slast_val > 75 else 0
        else:   
            self.sninety = 0 
            self.slast_val = 0 
            print(f"?? Column '{self.sninety_range}' not found in calc_df. Defaulting to 0.")

   
        print("ninety found :",self.sninety)
        print("last val :",self.slast_val)


        branges = [
            (self.calc_df['Close'] > self.calc_df['R2'], 'AboveR2'),
            ((self.calc_df['Close'] >= self.calc_df['R1']) & (self.calc_df['Close'] < self.calc_df['R2']), 'R1toR2'),
            ((self.calc_df['Close'] >= self.calc_df['Piv']) & (self.calc_df['Close'] < self.calc_df['R1']), 'PtoR1'),
            ((self.calc_df['Close'] >= self.calc_df['S1']) & (self.calc_df['Close'] < self.calc_df['Piv']), 'S1toP'),
            ((self.calc_df['Close'] >= self.calc_df['S2']) & (self.calc_df['Close'] < self.calc_df['S1']), 'S2toS1'),
            (self.calc_df['Close'] < self.calc_df['S2'], 'BelowS2')
            ]
        
        conditions, choices = zip(*branges)
        self.calc_df['bclose_range'] = np.array(np.select(conditions, choices, default=None), dtype=object)


        self.bninety_range = self.calc_df['bclose_range'].iloc[-1]

               
        if self.bninety_range in self.calc_df.columns:
            self.blast_val = self.calc_df[self.bninety_range].iloc[-1]
            self.bninety = 1 if self.blast_val > 75 else 0
        else:   
            self.bninety = 0 
            self.blast_val = 0 
            print(f"?? Column '{self.bninety_range}' not found in calc_df. Defaulting to 0.")

   
        print("ninety found :",self.bninety)
        print("last val :",self.blast_val)





        



               

   



        
        self.calc_df['vsell'] = np.where(
            (
                ((self.calc_df['sclose_range'] != 'R1toP') | ((self.calc_df['sclose_range'] == 'R1toP') & (self.calc_df['touched_R1'] == 1))) &
                ((self.calc_df['sclose_range'] != 'R2toR1') | ((self.calc_df['sclose_range'] == 'R2toR1') & (self.calc_df['touched_R2'] == 1))) &
                ((self.calc_df['sclose_range'] != 'PtoS1') | ((self.calc_df['sclose_range'] == 'PtoS1') & (self.calc_df['touched_P'] == 1))) &
                ((self.calc_df['sclose_range'] != 'S1toS2') | ((self.calc_df['sclose_range'] == 'S1toS2') & (self.calc_df['touched_S1'] == 1)))
                ), -1, 0 )
        
        
        self.calc_df['vbuy'] = np.where(
            (
                ((self.calc_df['bclose_range'] != 'S1toP') | ((self.calc_df['bclose_range'] == 'S1toP') & (self.calc_df['touched_S1'] == 1))) &
                ((self.calc_df['bclose_range'] != 'S2toS1') | ((self.calc_df['bclose_range'] == 'S2toS1') & (self.calc_df['touched_S2'] == 1))) &
                ((self.calc_df['bclose_range'] != 'PtoR1') | ((self.calc_df['bclose_range'] == 'PtoR1') & (self.calc_df['touched_P'] == 1))) &
                ((self.calc_df['bclose_range'] != 'R1toR2') | ((self.calc_df['bclose_range'] == 'R1toR2') & (self.calc_df['touched_R1'] == 1)))
                ), 1,  0)


        self.vbuy = self.calc_df['vbuy'].iloc[-1]
        self.vsell = self.calc_df['vsell'].iloc[-1]


        def validate_buy_condition(row):
            if row['bclose_range'] == 'S2toS1':
                return int(row['Close'] > row['S2'])
            elif row['bclose_range'] == 'S1toP':
                return int(row['Close'] > row['S1'])
            elif row['bclose_range'] == 'PtoR1':
                return int(row['Close'] > row['Piv'])
            elif row['bclose_range'] == 'R1toR2':
                return int(row['Close'] > row['R1'])
            elif row['bclose_range'] == 'BelowS2':
                return int(row['Close'] > row['S2'])
            else:
                return 0            
            
        def validate_sell_condition(row):
              if row['sclose_range'] == 'S1toS2':
                  return int(row['Close'] < row['S1'])
              elif row['sclose_range'] == 'PtoS1':
                  return int(row['Close'] < row['Piv'])
              elif row['sclose_range'] == 'R1toP':
                  return int(row['Close'] < row['R1'])
              elif row['sclose_range'] == 'R2toR1':
                  return int(row['Close'] < row['R2'])
              elif row['sclose_range'] == 'AboveR2':
                  return int(row['Close'] < row['R2'])
              else:
                  return 0            

        self.calc_df['buy_valid'] = self.calc_df.apply(validate_buy_condition, axis=1)
        self.calc_df['sell_valid'] = self.calc_df.apply(validate_sell_condition, axis=1)
        self.buy_valid = self.calc_df['buy_valid'].iloc[-1]
        self.sell_valid = self.calc_df['sell_valid'].iloc[-1]











        


        if 'squeeze' not in self.calc_df.columns:
            self.calc_df['squeeze'] = 0

        self.notrade=0

        if abs(self.upper - self.lower) / self.lower <= 0.006 :
            self.notrade=1
            print(f"Upper {self.upper} is close to lower {self.lower}")
            self.calc_df.loc[self.calc_df.index[-1], 'squeeze'] = self.notrade
        self.calc_df['squeeze_carry'] = self.calc_df['squeeze'].rolling(window=2, min_periods=1).max().shift(1)
        self.squeeze = self.calc_df['squeeze_carry'].iloc[-1]

        
        thres=0.001
        
        self.calc_df['Thres']= ((self.calc_df['High']<=self.calc_df['median'] * (1+ thres)) & 
                                (self.calc_df['Low']>=self.calc_df['median'] * (1- thres)) & 
                                (self.calc_df['Close']<=self.calc_df['median'] * (1+ thres)) & 
                                (self.calc_df['Close']>=self.calc_df['median'] * (1- thres))).astype(int)
        
        self.notrade2 = self.calc_df['Thres'].iloc[-1]

        print("Notrade:", self.notrade)
        print("Notrade2:", self.notrade2)



        self.calc_df.to_csv(csv_file_path,index=False)             


                    
      
  
        self.df_valid = self.calc_df[['Ppos', 'fclose']]


        self.df_unique = self.df_valid.drop_duplicates(subset=['Ppos', 'fclose'])

        self.df_unique = self.df_unique.dropna(subset=['fclose'])

        self.df_unique['prev_fclose_same_pos'] = self.df_unique.groupby('Ppos')['fclose'].shift(1)

        self.df_unique['chec'] = np.select(
            [
        (self.df_unique['Ppos'] == -1) & (self.df_unique['fclose'] > self.df_unique['prev_fclose_same_pos']),
        (self.df_unique['Ppos'] == 1) & (self.df_unique['fclose'] < self.df_unique['prev_fclose_same_pos'])
            ],
            [1, -1],
            default=0
            )

        self.checn = self.df_unique[self.df_unique['Ppos'] == -1]['chec'].iloc[-1] if len(self.df_unique[self.df_unique['Ppos'] == -1]) > 0 else 0
        self.checp = self.df_unique[self.df_unique['Ppos'] == 1]['chec'].iloc[-1] if len(self.df_unique[self.df_unique['Ppos'] == 1]) > 0 else 0


        buffer = 0.001        



        self.last_two_sm = self.df['smsignal'].iloc[-2:]





        self.lis = ['DAL']          

        self.var=Strategy.symb.get(self.symbol, 0)


        print("StoR : ",self.StoR)
        print("GStoR: ",self.GStoR)
        print("RtoS: ",self.RtoS)
        print("GRtoS: ",self.GRtoS)


        self.var=Strategy.symb.get(self.symbol, 0)

        self.save_position = self.has_saved_positions()


        self.current_hour = self.df.index[-1].hour 
        self.current_minute = self.df.index[-1].minute

        from datetime import time

        if time(self.current_hour, self.current_minute) >= time(14, 0) and self.mrntocur > 0:
            self.decb, self.decs = 1, 0
        elif time(self.current_hour, self.current_minute)  >= time(14, 0) and self.mrntocur < 0:
            self.decb, self.decs = 0, -1
        else:
            self.decb, self.decs = 1, -1


        conditions = {
            "sm": self.sm1==1,
            "preclose": self.preclose ==1,
            "PP": self.pp ==1 ,
            "vg": self.vols == 1,
            "Avoid": self.avoid !=1,
            "SupportNot502": not self.sup_res > 50,
            "var": self.var != 1,
            "current_position": self.save_position == 0,
            "cg": self.cg != -1
            }   
        
        failed_conditions = [key for key, value in conditions.items() if not value]

        if failed_conditions:
            print("Not Satisfied buy conditions :",failed_conditions)

        fail_count = len(failed_conditions)
        print("Buy Count : ",fail_count)


        conditions = {
            "sm": self.sm1==-1,
            "preclose": self.preclose ==-1,
            "PP": self.pp ==-1 ,
            "Avoid": self.avoid !=1,
            "SupportNot502": not self.res_sup > 50,
            "var": self.var != 1,
            "current_position": self.save_position == 0,
            "cg": self.cg != 1
            }   

        failed_conditions = [key for key, value in conditions.items() if not value]

        if failed_conditions:
            print("Not Satisfied sell conditions :",failed_conditions)

        fail_count = len(failed_conditions)
        print("Count : ",fail_count)
        print("Time : ",self.ctime)
        print("RSI :",self.rsi)
        print(f"MV  :==> {self.mv} | & SD : {self.sd}")


        self.close2 = self.load_close_pickle()
        self.current_position = self.load_position_pickle()

        self.last_two_sm = self.df['smsignal'].iloc[-2:]

        self.last_sp = self.calc_df['Supp'].iloc[-2] if len(self.calc_df) >= 2 else None


        if (self.last_two_sm == 1).all(): 
            self.sm1 = 1 
            print("SM result:",self.sm1)
        elif (self.last_two_sm == -1).all(): 
            self.sm1 = -1 
            print("SM result:",self.sm1)
        else:
            self.sm1 = 0 


        print(
            f"Earnings Date: {self.earnings_date} | "
            f"Dividend Date: {self.div_date} | "
            f"Earnings Difference: {self.earnings_diff} | "
            f"Dividend Difference: {self.div_diff}"
            )   


        return True

          
          
    def generate_signals2(self):
        from datetime import time
        
        self.current_date = self.df.index[-1].date() 
        self.current_time = self.df.index[-1].time() 
        self.current_hour = self.df.index[-1].hour 
        self.current_minute = self.df.index[-1].minute

        from datetime import time
        current_date = datetime.now()     
        current_time = current_date.time()
        current_hour = current_date.hour
        current_minute = current_date.minute

        
               
        print("Strategy class enter==>", Strategy.enter)
        print("Strategy class en2==>", Strategy.en2)
        self.sl=Strategy.sl.get(self.symbol, 0)
        self.tp=Strategy.tp.get(self.symbol, 0)

        self.var=Strategy.symb.get(self.symbol, 0)
        self.rtim = pd.to_datetime(Strategy.rtime.get(self.symbol, "00:00:00"), format="%H:%M:%S").time()
        self.re=Strategy.last_res.get(self.symbol, 0)
        self.su=Strategy.last_sup.get(self.symbol, 0)
        print("Strategy class sup==>", self.s1)
        print("Strategy class res==>", self.r1)
        self.current_position = self.load_position_pickle()
        print("Pikle pos==>", self.current_position)
        self.save_position = self.has_saved_positions()
        print("Any position Exists==>", self.save_position)
        self.pnl = self.load_pnl_pickle()
        print("PNL value==>", self.pnl)
        self.close2 = self.load_close_pickle()
        print("Close value==>", self.close2)
        self.pnlp = self.load_pnlp_pickle()
        print("PNLP value==>", self.pnlp)


             
        print("Strategy class SL==>", self.sl)
        print("Strategy class TP==>", self.tp)



        
        print(f"Time ==> {current_time} | Hour: {current_hour} | Minute: {current_minute}") 

        from datetime import time
        current_date = datetime.now()     
        current_time = current_date.time()
        current_hour = current_date.hour
        current_minute = current_date.minute

        print(f"earnings_diff: {repr(self.earnings_diff)} | div_diff: {repr(self.div_diff)}")

        if self.earnings_diff is None and self.div_diff is None :
           print("Success")
 
    
        self.bt_return = (
            Strategy.ticker_returns.get(self.instrument_name)                  
            or Strategy.ticker_returns.get(self.symbol)                      
            or 1.0
            )

        self.is_high_return = self.bt_return >= Strategy.HIGH_RETURN_THRESHOLD
        print(f"[PRIORITY] {self.symbol}: bt={self.bt_return:.2f} "
              f"high_return={self.is_high_return} "
              f"waiting_flag={Strategy.high_priority_waiting}")

        if (self.is_high_return
            and self.pp == 1
            and self.sup_res > 0
            and not self.sup_res > 60
            and self.current_position == 0
            and self.smawcross == 1
            and self.smacross == 1
            and self.close > self.sma50
            and self.gap == 0
            and self.var != 1
            and self.sm1 ==1
            and self.vols ==1)\
            and (( time(current_hour, current_minute) >= time(14, 31) ) and ((self.earnings_diff is None or self.earnings_diff > 2) and  (self.div_diff is None or self.div_diff > 2))  )\
            and( time(current_hour, current_minute) < time(20, 55)) :
            Strategy.high_priority_waiting = True
            print(f"[PRIORITY CLAIM] {self.symbol} bt={self.bt_return:.2f} "
          f"— low-return tickers blocked this cycle")


        priority_gate = (not Strategy.high_priority_waiting) or self.is_high_return
        

        if ( self.vols ==1 and self.pp ==1  and self.var != 1 and self.preclose ==1 and self.avoid !=1 and self.sm1 ==1 and self.current_position == 0 and self.cg==1  and self.sup_res > 0 and not self.sup_res > 60 and priority_gate )\
            and (( time(current_hour, current_minute) >= time(14, 31) ) and ((self.earnings_diff is None or self.earnings_diff > 2) and  (self.div_diff is None or self.div_diff > 2))  )\
            and( time(current_hour, current_minute) < time(20, 55)) :
          self.new_signal = 1
          Strategy.symb[self.symbol] = 1
          self.sign='BUY'
          Strategy.rtime[self.symbol] = self.ctime
          Strategy.en2 = 1
          Strategy.tp[self.symbol] = (1+0.007) * self.close
          Strategy.sl[self.symbol] = (1-0.005) * self.close 
          Strategy.symb[self.symbol] = 1 
          print(f"New buy signal with zero existing position for TP : {Strategy.tp.get(self.symbol, 0)}, today_open: {self.today_open}, today_close : {self.close}, yes_piv : {self.yes_piv}, yes_mean : {self.fivemv} , mid : {self.midpoint} , todaymean: {self.today_mean}, MAC : {self.mac}")






        if (self.current_position == 1  and (self.pp ==-1 or  self.gp == -1) ) :
          print(f"position exit buy ")


        if (self.current_position == 1  and (self.pp ==-1 or (self.pnlp < -0.05) or (self.close < self.sma50) or (self.close < self.smaw25) or (self.last_sp is not None and self.close < self.last_sp) or ((self.earnings_diff is not None and self.earnings_diff <= 2) or  (self.div_diff is not None and self.div_diff <= 2) ) ) )  :
          self.new_signal = 0
          self.sign='SELL'
          self.qty = self.position_quantity
          Strategy.symb[self.symbol] = 1
          print(f"New sell signal with existing buy position or timeout using Manual Close {self.pnlp} ")

          



               
          


  
           
  
        


        print("Current pos==>", self.current_position)
        print("New signal==>", self.new_signal)
  


    def place_order(self):

        self.qty = abs(int(self.qty))
        if self.new_signal != self.current_position and self.new_signal != None  :
            self.trade_client = TradeClient(self.client_config)
            self.pos =self.trade_client.get_positions(sec_type=SecurityType.STK, currency=Currency.ALL, market=Market.ALL, symbol=None, sub_accounts=None)
            self.transaction_dicts = [{attr: getattr(transaction, attr) for attr in vars(transaction)} for transaction in self.pos]
            self.pos = pd.DataFrame(self.transaction_dicts)
            self.position=self.pos.copy()



            if not self.position.empty:
               self.position['contract'] = self.position['contract'].astype(str).str.split('/').str[0]
               self.position=self.position[self.position['contract']== self.symbol]

               if not self.position.empty:
                  self.position_quantity2 = self.position['quantity']
                  self.qty=self.position_quantity2.to_string(index=False)
                  self.qty = abs(int(self.qty))
                  self.current_position = 1 if not self.position.empty else 0
                  print("Current position in place order ",self.current_position)



            if self.current_position ==1 :
                self.contract = stock_contract(symbol=self.symbol, currency='USD')
                self.stock_order = market_order(account=self.client_config.account, contract=self.contract, action=self.sign, quantity=self.qty)
                self.save_position_pickle(0)
                print("Im here in order table5")
            else:
                self.contract = stock_contract(symbol=self.symbol, currency='USD') 
                self.order = market_order(account=self.client_config.account, contract=self.contract, action=self.sign, quantity=None)
                self.res = self.trade_client.get_estimate_tradable_quantity(self.order)
                current_price = self.close
                max_qty_by_budget = int(2000 / current_price)
                available_price = self.close * abs(int(self.res.financing_quantity))
                print("Available price :",available_price)

                if self.optpo == 1 :
                   self.qty = min(abs(int(self.res.financing_quantity)), max_qty_by_budget)
                else: 
                   self.qty = min(abs(int(self.res.financing_quantity)), max_qty_by_budget)

                if available_price < 500 :
                   return

                self.stock_order = market_order(account=self.client_config.account, contract=self.contract, action=self.sign, quantity=self.qty)
                if self.sign =="BUY" :
                   self.save_position_pickle(1)
                else:
               	   self.save_position_pickle(-1)
            print(f"Place order step : {self.current_position}, signal :{self.new_signal}, quantity : {self.qty}")
            print("Params ",self.client_config.account," ","contract = ",self.contract, " ","action = ",self.sign, "quantity = ",self.qty)
            Params = f"Params {self.client_config.account}, contract = {self.contract}, action = {self.sign}, quantity = {self.qty}"
            self.current_position = self.load_position_pickle()
            print("Pikle pos==>", self.current_position)

            try:
                if (self.qty >= 1 or self.qty < 0) and self.qty !=0 :
                    	self.trade_client.place_order(self.stock_order)
            except Exception as e:
               self.save_position_pickle(0)
               logging.info("An error occurred while placing the order: %s", e)
        else:
            print('No need to place a new order')      
     
    def contractoption(self):
        
        self.osymbol = np.nan
        self.expiry = np.nan
        self.right = np.nan
        self.strike = np.nan
        self.option_action = np.nan
        
        self.trade_client = TradeClient(self.client_config)
        self.posopt =self.trade_client.get_positions(sec_type=SecurityType.OPT, currency=Currency.ALL, market=Market.ALL, symbol=None, sub_accounts=None)
        self.transaction_dicts = [{attr: getattr(transaction, attr) for attr in vars(transaction)} for transaction in self.posopt]
        self.posop = pd.DataFrame(self.transaction_dicts)
        
        self.option_position = 1 if not self.posop.empty else 0
            
        if not self.posop.empty:
            self.position_quantity = self.posop['quantity'][0]
            self.contractop = str(self.posop['contract'].iloc[-1]) if not pd.isna(self.posop['contract'].iloc[-1]) else ""
            self.quantityop = self.posop['quantity'].iloc[-1]
            print(self.contractop)
            print(self.quantityop)
        
            if isinstance(self.contractop, str) and self.contractop:
                pattern = r"([A-Z]+)\s+(\d{6})([CP])(\d{8})"
                match = re.search(pattern, self.contractop)

                if match:
                    self.osymbol = match.group(1)  
                    self.expiry = "20" + match.group(2)     
                    self.right = "CALL" if match.group(3) == "C" else "PUT"
                    self.strike = int(match.group(4)) / 1000  
                
            print(f"Symbol: {self.osymbol}, Expiry: {self.expiry}, Right: {self.right}, Strike: {self.strike}")
            aa = self.trade_client.get_transactions(symbol=self.symbol,put_call=self.right, expiry=self.expiry ,strike=self.strike ,sec_type=SecurityType.OPT)
            transaction_dicts = [{attr: getattr(transaction, attr) for attr in vars(transaction)} for transaction in aa]
            op = pd.DataFrame(transaction_dicts).iloc[[0]]
            self.option_action=op['action'][0]
            print("Quantity:", self.position_quantity)
    
            
        print("Expiry:", self.expiry)
        print("Right:", self.right)
        print("Strike:", self.strike)
        print("Action:", self.option_action)
        print("New Signal:", self.new_signal)
        print("Existing Position:", self.option_position)
            
        from datetime import datetime
        ticker = yf.Ticker(self.symbol)
        
        expirations = ticker.options 
        print(f"Expirations from API: {expirations}")
        expirations_dt = [datetime.strptime(date, "%Y-%m-%d") for date in expirations]
        ny_tz = pytz.timezone("America/New_York")
        today_ny = datetime.now(ny_tz).date()                               

        print(f"Today's Date (New York): {today_ny}")
        future_expiries = [date for date in expirations_dt if date.date() > today_ny]

        expiry = future_expiries[1]
        print(f"Selected Expiry: {expiry}")
        expiry = future_expiries[1].strftime("%Y-%m-%d")                            
                  
        if self.posop.empty:
            self.expiry = datetime.strptime(expiry, '%Y-%m-%d').strftime('%Y%m%d') 
            print(f"Selected Expiry: {self.expiry}")
            

        option_chain = ticker.option_chain(expiry)

        qqq_price = ticker.history(period="1d")["Close"].iloc[-1]
        print(f"\n Current QQQ Price: {qqq_price:.2f}")

        atm_call = option_chain.calls.iloc[(option_chain.calls["strike"] - qqq_price).abs().argsort()[:1]]
        atm_put = option_chain.puts.iloc[(option_chain.puts["strike"] - qqq_price).abs().argsort()[:1]]

        print("\n **ATM CALL Option**")
        print(atm_call[['contractSymbol', 'strike', 'lastPrice', 'openInterest', 'volume']])
        
        if not self.posop.empty:
            atm_call_strike = self.strike
            atm_put_strike = self.strike
        else:
            atm_call_strike = atm_call["strike"].iloc[0]
            atm_put_strike = atm_put["strike"].iloc[0]

        print("\n **ATM PUT Option**")
        print(atm_put[['contractSymbol', 'strike', 'lastPrice', 'openInterest', 'volume']])

        
        self.put_contract = option_contract_by_symbol(self.symbol, self.expiry, strike=atm_put_strike, put_call='PUT', currency='USD')


        print(f"Symbol: {self.symbol}")
        print(f"Expiry: { self.expiry}")
        print(f"Strike Price: {atm_call_strike}")
             

        if pd.isna(self.right) and self.sign == "BUY":
            self.contract_op = option_contract_by_symbol(self.symbol, self.expiry, strike=atm_call_strike, put_call='CALL', currency='USD')
            self.signop="BUY"
            self.qty=1
            print("CALL BUY")
        elif pd.isna(self.right) and self.sign == "SELL":
            print("PUT BUY")
            self.qty=1
            self.contract_op = option_contract_by_symbol(self.symbol, self.expiry, strike=atm_put_strike, put_call='PUT', currency='USD')
            self.signop="BUY" 
        elif self.right == "CALL" and self.sign == "SELL":
            print("CALL SELL")
            self.qty=1
            self.signop="SELL"
            self.contract_op = option_contract_by_symbol(self.symbol, self.expiry, strike=atm_call_strike, put_call='CALL', currency='USD')
        elif self.right == "PUT" and self.sign == "BUY":
            print("PUT SELL")
            self.signop="SELL"
            self.qty=1
            self.contract_op = option_contract_by_symbol(self.symbol, self.expiry, strike=atm_put_strike, put_call='PUT', currency='USD')
 
          
            
 
    def place_ordero(self):
        self.qty = abs(int(self.qty))
        if self.new_signal != self.option_position and (self.qty >= 1) and self.qty !=0 :
            self.order.action = self.signop
            print(f"Place order step : {self.current_position}, signal :{self.new_signal}, quantity : {self.qty}")
            print("Params ",self.client_config.account," ","contract = ",self.contract_op, " ","action = ",self.signop, "quantity = ",self.qty)
            try:
                self.stock_order = market_order(account=self.client_config.account, contract=self.contract_op, action=self.signop, quantity=1)
                self.trade_client.place_order(self.stock_order)
            except ApiException as e:
                print(f"API Error: {e}")
            except Exception as e:
               print("An error occurred while placing the order: %s", e)
        else:
            print('No need to place a new order')
          
    
     
                
  
   


def send_email(sender_email, sender_password, receiver_email, subject, body):
    msg = MIMEMultipart()
    msg['From'] = sender_email
    msg['To'] = receiver_email
    msg['Subject'] = subject

    msg.attach(MIMEText(body, 'plain'))

    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)                              
        server.starttls()                        
        server.login(sender_email, sender_password)                              

        server.sendmail(sender_email, receiver_email, msg.as_string())
        print("Email sent successfully!")

    except Exception as e:
        print("Error sending email:", str(e))

    finally:
        server.quit()




sender_email = "manoj.ms4@gmail.com"
sender_password = "kext ueob axrt ycey"
receiver_email = "sekar.manojkumar@yahoo.com"
subject = "Trade"
body = "This is the body of the email."

def tiger(symbol):
    with open(r'key.pem', 'r') as file:
        private_key = file.read()
    sandbox=False
    client_config = TigerOpenClientConfig(sandbox_debug=sandbox)
    client_config.private_key = private_key
    client_config.tiger_id = '20153070'
    client_config.account = '50730699' 
    client_config.language = Language.en_US 
    client_config.timezone = 'US/Eastern'  
    trade_client = TradeClient(client_config)
    contract = stock_contract(symbol=symbol, currency='USD')
    order = market_order(account=client_config.account, contract=contract, action='BUY', quantity=None)
    res = trade_client.get_estimate_tradable_quantity(order)
    buy_quantity = res.financing_quantity -9
    print("Estimated Buy Quantity :",buy_quantity) 
    sell_order = market_order(account=client_config.account, contract=contract, action='SELL', quantity=None)
    sellres = trade_client.get_estimate_tradable_quantity(sell_order)
    sell_quantity = sellres.financing_quantity -9
    print("Estimated sell Quantity :",sell_quantity)
    return buy_quantity,sell_quantity

def get_position():
    with open(r'key.pem', 'r') as file:
        private_key = file.read()
    sandbox=False
    client_config = TigerOpenClientConfig(sandbox_debug=sandbox)
    client_config.private_key = private_key
    client_config.tiger_id = '20153070'
    client_config.account = '50730699' 
    client_config.language = Language.en_US 
    client_config.timezone = 'US/Eastern'
    trade_client = TradeClient(client_config)
    pos =trade_client.get_positions(sec_type=SecurityType.STK, currency=Currency.ALL, market=Market.ALL, symbol=None, sub_accounts=None)
    transaction_dicts = [{attr: getattr(transaction, attr) for attr in vars(transaction)} for transaction in pos]
    pos = pd.DataFrame(transaction_dicts)
    position=pos.copy()
    print(position)
    if not position.empty:
        current_position = 1
        position['contract'] = position['contract'].astype(str).str.split('/').str[0]
        if 'BA' in position['contract'].values:
           current_position = 0
    
    today_date = datetime.today().strftime('%Y-%m-%d')
    pickle_file = f"live1/position_int_{today_date}.pkl"

    saved_data = {}
    pnl_data = {}
    close_data = {}
    pnlp_data = {}
    if not position.empty and 'contract' in position.columns and 'quantity' in position.columns:
        position['contract'] = position['contract'].astype(str).str.split('/').str[0]

        position.columns = position.columns.str.strip()

        for _, row in position.iterrows():
            symbol = row['contract']
            qty = row['quantity']
            if symbol in ('BA','MRNA'):
                continue

            if pd.notnull(qty):
                saved_data[symbol] = 1 if qty > 0 else -1
                unrealized = row['unrealized_pnl'] if 'unrealized_pnl' in row and pd.notnull(row['unrealized_pnl']) else 0.0
                unrealizedpnlp = row['unrealized_pnl_percent'] if 'unrealized_pnl_percent' in row and pd.notnull(row['unrealized_pnl_percent']) else 0.0
                pnl_data[symbol] = {'unrealized': unrealized}
                pnlp_data[symbol] = {'unrealizedpnlp': unrealizedpnlp}
                avg_cost = row['average_cost'] if 'average_cost' in row and pd.notnull(row['average_cost']) else 0.0
                close_data[symbol] = {'close': avg_cost}
        
    with open(pickle_file, "wb") as f:
        pickle.dump({'positions': saved_data, 'pnl': pnl_data,'pnlp': pnlp_data,'close': close_data}, f)

    print(f"?? Snapshot saved ? {pickle_file}")
    print(f"?? Symbol position map ? {saved_data if saved_data else 'No positions'}")

    
    today_date = datetime.today().strftime('%Y-%m-%d')
    pickle_file = f"live1/position_int_{today_date}.pkl"
    saved_data = {}

    if os.path.exists(pickle_file):
        with open(pickle_file, "rb") as f:
            saved_data = pickle.load(f)
            print(saved_data)


def downloadtic(tickers):
    ticker_data = {}
    end_date = datetime.now()                                       
    start_date = end_date - timedelta(days=600)             
    start_date_str = start_date.strftime('%Y-%m-%d')
    end_date_str = (end_date + timedelta(days=1)).strftime('%Y-%m-%d')

    df = yf.download(tickers, interval='1h', start=start_date_str,end=end_date_str, auto_adjust=True, group_by='ticker')


    for ticker in tickers:
        if isinstance(df.columns, pd.MultiIndex):
            ticker_df = df[ticker].copy()
        else:
            ticker_df = df.copy()

        ticker_df.reset_index(inplace=True)

        if isinstance(ticker_df.columns, pd.MultiIndex):
            ticker_df.columns = ticker_df.columns.droplevel(0)

        ticker_df["Datetime"] = pd.to_datetime(ticker_df["Datetime"])
        ticker_df.set_index("Datetime", inplace=True)
        ticker_df.index = ticker_df.index.tz_convert("America/New_York")

        expected_columns = ["Open", "High", "Low", "Close", "Volume"]
        ticker_df.columns = expected_columns

        ticker_df.index = pd.to_datetime(ticker_df.index)

        ticker_data[ticker] = ticker_df

    return ticker_data


def check_pre_trade(ticker, hold_days=14):
    stock = yf.Ticker(ticker)
    today = datetime.today().date()
    exit_date = today + timedelta(days=hold_days)

    result = {
        "Ticker":           ticker.upper(),
        "Hold Days":        hold_days,
        "Next Earnings":    None,
        "Earnings Diff(d)": None,
        "Earnings Flag":    "?? Not announced",
        "Next Ex-Div":      None,
        "Div Diff(d)":      None,
        "Div Flag":         "-",
    }

    print(f"\n{'='*50}")
    print(f"Pre-Trade Check: {ticker.upper()}")
    print(f"Today: {today}  |  Planned exit: {exit_date}  ({hold_days}d window)")
    print('='*50)

    print("\n?? EARNINGS:")
    try:
        cal = stock.calendar
        if isinstance(cal, dict) and 'Earnings Date' in cal:
            earn_dates = cal['Earnings Date']
            earn_date = earn_dates[0] if isinstance(earn_dates, list) else earn_dates
            if hasattr(earn_date, 'date'):
                earn_date = earn_date.date()

            days_to_earn = abs(earn_date - today).days
            print(f"  Next earnings : {earn_date}")
            print(f"  Days away     : {days_to_earn}")

            result["Next Earnings"]    = earn_date
            result["Earnings Diff(d)"] = days_to_earn

            if days_to_earn == 0:
                msg = "?? TODAY"
                print(f"  ?? EARNINGS TODAY  Do NOT enter this trade! Wait for results + reaction.")
            elif days_to_earn < 0:
                msg = f"? passed ({abs(days_to_earn)}d ago)"
                print(f"  ??  Earnings date already passed ({abs(days_to_earn)} days ago).")
            elif today <= earn_date <= exit_date:
                msg = f"?? IN WINDOW ({days_to_earn}d)"
                print(f"  ??  WARNING: Earnings falls WITHIN your {hold_days}-day hold window!")
            else:
                msg = f"? safe ({days_to_earn}d away)"
                print(f"  ? Earnings is outside your hold window  safe.")

            result["Earnings Flag"] = msg

        else:
            print(f"  ??  No upcoming earnings date found.")
            print(f"  ??  Likely recently reported  next Q1 FY27 date expected in Jul/Aug 2026.")
            print(f"  ? No earnings risk for short-term trade.")
            result["Earnings Flag"] = "?? Recently reported"

    except Exception as e:
        print(f"  ??  Could not fetch earnings date: {e}")

    print("\n?? DIVIDENDS:")
    try:
        divs = stock.dividends
        if divs is not None and not divs.empty:
            divs.index = divs.index.tz_localize(None) if divs.index.tz is not None else divs.index

            print(f"  Last 3 dividends (history):")
            for dt, amt in divs.tail(3).items():
                print(f"    {dt.date()}  ?  {amt:.4f}")

            if len(divs) >= 2:
                last_date = divs.index[-1].date()
                last_amt  = divs.iloc[-1]

                dates   = [d.date() for d in divs.index]
                gaps    = [(dates[i+1] - dates[i]).days for i in range(len(dates)-1)]
                avg_gap = sum(gaps) / len(gaps)

                if avg_gap <= 100:
                    pattern    = "Quarterly (~90d)"
                    cycle_days = 91
                elif avg_gap <= 200:
                    pattern    = "Semi-annual (~180d)"
                    cycle_days = 182
                else:
                    pattern    = "Annual (~365d)"
                    cycle_days = 365

                estimated_next = last_date + timedelta(days=cycle_days)
                if estimated_next < today:
                    estimated_next = estimated_next + timedelta(days=cycle_days)

                days_to_div = abs(estimated_next - today).days

                print(f"\n  ?? Dividend pattern      : {pattern}")
                print(f"  ?? Estimated next ex-date: {estimated_next}")
                print(f"  ?? Expected amount       : ~{last_amt:.4f} (based on last dividend)")

                result["Next Ex-Div"]  = estimated_next
                result["Div Diff(d)"]  = days_to_div

                if today <= estimated_next <= exit_date:
                    print(f"  ??  WARNING: Estimated ex-date falls WITHIN your {hold_days}-day hold window!")
                    result["Div Flag"] = f"?? IN WINDOW ({days_to_div}d)"
                else:
                    print(f"  ? Estimated ex-date is {days_to_div} days away  outside your hold window.")
                    result["Div Flag"] = f"? safe ({days_to_div}d away)"
            else:
                print("  ??  Not enough history to estimate next ex-date.")
        else:
            print("  ??  No dividend history found.")
    except Exception as e:
        print(f"  ??  Could not fetch dividend data: {e}")

    print("\n" + '='*50)
    return result


pretrade_map = {}               

last_date = None
last_date2 = None  
getquantity = {}
def task():
        global last_date2,last_date,getquantity,pretrade_map

        import timeit
        import time
        from datetime import datetime, time as dt_time, date, timedelta
    
        now = datetime.now().time()    

        now_utc = datetime.now(pytz.utc)
        today = now_utc.strftime('%Y-%m-%d')

        get_position()

        today_date = datetime.today().strftime('%Y-%m-%d')
        pickle_file = f"live1/position_int_{today_date}.pkl"


        tickers = []                             
        data = None

        if os.path.exists(pickle_file):
            with open(pickle_file, "rb") as f:
                data = pickle.load(f)

        if isinstance(data, dict):
            position_data = data.get('positions', data)

            tickers = list(position_data.keys())

        print("Tickers:", tickers)


        if now >= dt_time(0, 0):
            file_path = 'param.csv'
            filtered_df = pd.read_csv(file_path)          
            
            Strategy.high_priority_waiting = False
            print("[PRIORITY] Reset high_priority_waiting = False for new cycle")
            
            Strategy.high_priority_waiting = False
            print("[PRIORITY] Reset high_priority_waiting = False for new cycle")

            if not Strategy.ticker_returns and 'return' in filtered_df.columns:
                Strategy.ticker_returns = {
                    str(r['ticker']): float(r['return'])
                    for _, r in filtered_df.iterrows()
                    if pd.notna(r.get('return', None))
                    }
                print(f"[PRIORITY] Loaded {len(Strategy.ticker_returns)} returns")
                top10 = sorted(Strategy.ticker_returns.items(), key=lambda x: x[1], reverse=True)[:10]
                print(f"[PRIORITY] Top10: {top10}")
            if 'return' in filtered_df.columns:
                filtered_df = filtered_df.sort_values('return', ascending=False).reset_index(drop=True)
                
            tics = filtered_df['ticker'].unique().tolist()
            
            if tickers:
                tics.extend(tickers)
                filtered_df = pd.concat([filtered_df, pd.DataFrame({'ticker': tickers})],ignore_index=True).drop_duplicates('ticker')
                filtered_df['ind'] = filtered_df['ind'].fillna('Yes')
                print(tics)

            today = date.today()
            if last_date != today:       
                for i in range(0, len(tics), 9):
                    batch = tics[i:i+9]
                    print(batch)
                    for tic in batch:
                        getquantity[tic] = {
                            "buy_quantity": 0,
                            "sell_quantity": 0 }
                        try:
                            getquantity[tic]["buy_quantity"] = 0
                            getquantity[tic]["sell_quantity"] = 0
                        except Exception as e:
                            print(f"Error processing {tic}: {e}")

                last_date = today 
                print(getquantity)
                pretrade_map = {}
                for t in tics:
                    ticker_yf = t 
                    result = check_pre_trade(ticker_yf, hold_days=14)
                    pretrade_map[t] = {
                        "earnings_date": result["Next Earnings"],
                        "div_date": result["Next Ex-Div"],
                        "earnings_diff": result["Earnings Diff(d)"],
                        "div_diff":      result["Div Diff(d)"],
                        }
                print("\n--- Pre-Trade Summary ---")
            
                print("\n" + "="*95)
                print(f"{'?? PRE-TRADE SUMMARY':^95}")
                print("="*95)
                print(f"  {'Ticker':<16} {'Earnings Date':<15} {'E.Diff':>8}  {'Div Date':<15} {'D.Diff':>8}  {'Flags'}")
                print("-"*95)
                
                def fmt_date(val):
                    return str(val) if val is not None else "N/A"
                
                def fmt_diff(val):
                    return f"{val}d" if val is not None else "N/A"
                
                def flag(diff, hold_days=14):
                    if diff is None:              return "??  N/A"
                    if diff == 0:                 return "?? TODAY"
                    if diff < 0:                  return "? passed"
                    if diff <= hold_days:         return "??  IN WINDOW"
                    return                               "? safe"
                
                for sym, vals in pretrade_map.items():
                    ed   = fmt_date(vals['earnings_date'])
                    dd   = fmt_date(vals['div_date'])
                    edif = fmt_diff(vals['earnings_diff'])
                    ddif = fmt_diff(vals['div_diff'])
                    ef   = flag(vals['earnings_diff'])
                    df_  = flag(vals['div_diff'])
                    
                    warn   = "??" in ef or "??" in ef or "??" in df_ or "??" in df_
                    prefix = "? " if warn else "  "
                    
                    print(f"{prefix}{sym:<16} {ed:<15} {edif:>8}  {dd:<15} {ddif:>8}  E:{ef}  D:{df_}")

                print("="*95)

        now_utc = datetime.now(pytz.utc)
        print(f"Current Time After Login: {now_utc}")


        now = datetime.now()
        current_time = datetime.now()

        now = datetime.now()
        now_utc = datetime.now(pytz.utc)
        results = []
        
        now = datetime.now()
        if now.hour < 13 or (now.hour == 13 and now.minute <= 39):
             next_run = now.replace(second=10, microsecond=0) + timedelta(minutes=1)
             wait_seconds = (next_run - now).total_seconds()
             if wait_seconds < 0:
                 wait_seconds = 0
             print(f"Waiting {int(wait_seconds)} seconds until next 1-min run at {next_run.strftime('%Y-%m-%d %H:%M:%S')}")
             time.sleep(wait_seconds)
             print("Running scheduled task at the beginning of the minute:", datetime.now())
             try:
                 df=downloadtic(tics)
             except Exception as e:
                 print(f"Failed to download: {e}")
             for _, row in filtered_df.iterrows():
                instrument_name = row['ticker']
                mv = row['mv']
                sd = row['sd']
                sm = row['sm']
                ln = row['ln']
                ind = row['ind']
                dec = row['dec']
                rate = row['respect_rate']

                current_symb_data = getquantity.get(instrument_name, {})
                buy = current_symb_data.get("buy_quantity", 0)
                sell = current_symb_data.get("sell_quantity", 0)
                if ind == 'Yes':
                    try:
                        print(f"Task executing {instrument_name}", datetime.now().strftime("%Y-%m-%d %H:%M:%S")) 

                        pt = pretrade_map.get(instrument_name, {"earnings_diff": None, "div_diff": None})
                        earnings_date=pt["earnings_date"]
                        div_date=pt["div_date"] 
                        earnings_diff=pt["earnings_diff"]
                        div_diff=pt["div_diff"]
    
                        app = Strategy(instrument_name, mv, sd, sm, ln, dec,buy,sell,df[instrument_name],rate,earnings_date,div_date,earnings_diff,div_diff)                                       

                        ppos_last = app.calc_df['Ppos'].iloc[-1]
                        results.append({
                            'Symbol': instrument_name,
                            'Ppos': ppos_last,
                            'Close': app.close,
                            'Support': app.sp,
                            'Resistance': app.rs,
                            'SMACross': app.smacross,
                            'SMAWCross': app.smawcross,
                            'SMApct': app.sma_diff_pct,
                            'clspct': app.cls_pct,
                            'vol': app.vols,
                            'gap': app.gap

                            })

                    except Exception as e:
                        print(f"Failed to schedule task: {e}")
                    print(f"Task executed {instrument_name}", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                    print("#"*60)
        else:


            
            next_minute = ((now.minute // 15) * 15) + 14
            if next_minute >= 60:
                next_run = now.replace(hour=now.hour + 1 if now.hour < 23 else 0, minute=0, second=1, microsecond=0)
            else:
                next_run = now.replace(minute=next_minute, second=20, microsecond=0)

            if next_run <= now:
                next_run += timedelta(minutes=15)
            wait_seconds = (next_run - now).total_seconds()
            if wait_seconds < 0:
                wait_seconds = 0
                print(f"Waiting {int(wait_seconds)} seconds until next 5-min run at {next_run.strftime('%Y-%m-%d %H:%M:%S')}")
            time.sleep(wait_seconds)
            print("Running scheduled task at the end of the 4th minute of the 5-min interval:", datetime.now())
            now_utc = datetime.now(pytz.utc)
            print(f"Current Time Before Login: {now_utc}")
            try:
                df=downloadtic(tics)
            except Exception as e:
                print(f"Failed to download: {e}")
            for _, row in filtered_df.iterrows():
               instrument_name = row['ticker']
               mv = row['mv']
               sd = row['sd']
               sm = row['sm']
               ln = row['ln']
               ind = row['ind']
               dec = row['dec']
               rate = row['respect_rate']

               current_symb_data = getquantity.get(instrument_name, {})
               buy = current_symb_data.get("buy_quantity", 0)
               sell = current_symb_data.get("sell_quantity", 0)
               if ind == 'Yes':
                   try: 
                       pt = pretrade_map.get(instrument_name, {"earnings_diff": None, "div_diff": None})
                       earnings_date=pt["earnings_date"]
                       div_date=pt["div_date"] 
                       earnings_diff=pt["earnings_diff"]
                       div_diff=pt["div_diff"]
    
                       print(f"Task executing {instrument_name}", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                       app = Strategy(instrument_name, mv, sd, sm, ln, dec,buy,sell,df[instrument_name],rate,earnings_date,div_date,earnings_diff,div_diff)                                       
                       ppos_last = app.calc_df['Ppos'].iloc[-1]
                       results.append({
                            'Symbol': instrument_name,
                            'Ppos': ppos_last,
                            'Close': app.close,
                            'Support': app.sp,
                            'Resistance': app.rs,
                            'SMACross': app.smacross,
                            'SMAWCross': app.smawcross,
                            'SMApct': app.sma_diff_pct,
                            'clspct': app.cls_pct,
                            'vol': app.vols,
                            'gap': app.gap
                            })

                   except Exception as e:
                        print(f"Failed to schedule task: {e}")
                   print(f"Task executed {instrument_name}", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                   print("#"*60)

        summary_df = pd.DataFrame(results)

        print("\n===== TICKER SUMMARY =====")
        print(summary_df.to_string(index=False))
        summary_df.to_csv("USPos.csv",index=False)




start_time = "13:29:00"
end_time = "19:59:59"

def is_trading_day(date):
    nyse = mcal.get_calendar('NYSE')
    trading_days = nyse.valid_days(start_date=date, end_date=date)
    return not trading_days.empty

def is_weekend(date):
    return date.weekday() >= 5

def schedule_task(start_time, end_time):
    try:
        now_utc = datetime.now(pytz.utc)
        today = now_utc.strftime('%Y-%m-%d')
        current_time = now_utc.time()                                                
        
        start_time_c = datetime.strptime(start_time, "%H:%M:%S").time()
        end_time_c = datetime.strptime(end_time, "%H:%M:%S").time()

        if start_time_c <= current_time <= end_time_c and not is_weekend(now_utc):
            if is_trading_day(today):
                task()
            else:
                print(f"{today} is not a trading day. Task will not run.")
    except Exception as e:
        print(f"Failed to schedule task: {e}")



while True:
    schedule_task(start_time, end_time)  
    time.sleep(60)
