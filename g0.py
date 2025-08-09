# Required installations:
# pip install dydx-v4-client mnemonic torch numpy pandas matplotlib requests

import asyncio
import os
import json
import time
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from mnemonic import Mnemonic
from dydx_v4_client.network import make_testnet
from dydx_v4_client.node.client import NodeClient
from dydx_v4_client.indexer.rest.indexer_client import IndexerClient
from dydx_v4_client.faucet_client import FaucetClient
from dydx_v4_client.wallet import Wallet
from dydx_v4_client.node.market import ShortTermOrder, ClobPairId
from enum import Enum

# Define enums if constants are not available
class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"

class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"

class TimeInForce(Enum):
    IOC = "IOC"  # Immediate or Cancel
    GTT = "GTT"  # Good Till Time

# Configuration
MARKET = "BTC-USD"
RISK_PER_TRADE = 0.01  # 1%
STOP_LOSS_PCT = 0.02  # 2%
CANDLE_RESOLUTION = "1HOUR"
HISTORY_LIMIT = 500
PREDICTION_HORIZON = 1
SEQUENCE_LENGTH = 50
TRAIN_EPOCHS = 10
BATCH_SIZE = 32
SLEEP_INTERVAL = 3600
MNEMONIC_FILE = "dydx_mnemonic.txt"

# LSTM Model
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=2, output_size=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

class TimeSeriesDataset(Dataset):
    def __init__(self, data, seq_length):
        self.data = data
        self.seq_length = seq_length

    def __len__(self):
        return len(self.data) - self.seq_length

    def __getitem__(self, idx):
        return (
            self.data[idx:idx + self.seq_length],
            self.data[idx + self.seq_length]
        )

async def main():
    print("Starting dYdX Testnet Trading Bot...")

    # Setup network with explicit URLs to avoid http(s) warning
    network = make_testnet(
        node="grpc.testnet.dydx.exchange:443",
        rest_indexer="api.testnet.dydx.exchange",
        ws_indexer="ws.testnet.dydx.exchange",
        faucet="faucet.testnet.dydx.exchange"
    )

    # Connect clients
    node_client = await NodeClient.connect(network.node)
    indexer_client = IndexerClient(network.rest_indexer)

    # Create or load wallet
    if not os.path.exists(MNEMONIC_FILE):
        print("Generating new mnemonic...")
        mn = Mnemonic("english")
        mnemonic = mn.generate(strength=256)
        with open(MNEMONIC_FILE, "w") as f:
            f.write(mnemonic)
        print(f"Mnemonic generated and saved to {MNEMONIC_FILE}. BACKUP THIS SECURELY!")
        print(f"Mnemonic: {mnemonic}")
    else:
        with open(MNEMONIC_FILE, "r") as f:
            mnemonic = f.read().strip()
        print(f"Loaded mnemonic from {MNEMONIC_FILE}")

    wallet = await Wallet.from_mnemonic(mnemonic, network.chain_id)
    address = wallet.address
    print(f"Wallet address: {address}")

    # Faucet for testnet funds
    async def check_and_faucet():
        subaccount = await indexer_client.account.get_subaccount(address, 0)
        balance = float(subaccount.quote_balance)
        print(f"Current USDC balance: {balance}")
        if balance < 1000:
            print("Requesting faucet funds...")
            faucet = FaucetClient(network.faucet)
            await faucet.faucet(address, 0, 1000000000)  # 1000 USDC in quantums
            print("Faucet requested. Waiting 10s for processing...")
            await asyncio.sleep(10)

    await check_and_faucet()

    # Fetch historical data
    async def fetch_candles(limit=HISTORY_LIMIT):
        candles = await indexer_client.markets.get_perpetual_market_candles(
            MARKET, CANDLE_RESOLUTION, limit=limit
        )
        df = pd.DataFrame([c for c in candles.candles])
        df["startedAt"] = pd.to_datetime(df["startedAt"])
        df = df.sort_values("startedAt")
        df["close"] = pd.to_numeric(df["close"])
        print(f"Fetched {len(df)} candles.")
        return df

    historical_df = await fetch_candles()
    prices = historical_df["close"].values.reshape(-1, 1)

    # Scaler and training
    scaler = MinMaxScaler()
    scaled_prices = scaler.fit_transform(prices)

    def train_model(data):
        dataset = TimeSeriesDataset(data, SEQUENCE_LENGTH)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        model = LSTMModel()
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        model.train()
        for epoch in range(TRAIN_EPOCHS):
            for seq, labels in loader:
                seq = seq.unsqueeze(-1).float()
                labels = labels.unsqueeze(-1).float()
                optimizer.zero_grad()
                output = model(seq)
                loss = criterion(output, labels)
                loss.backward()
                optimizer.step()
            print(f"Epoch {epoch+1}/{TRAIN_EPOCHS}, Loss: {loss.item():.6f}")
        return model

    model = train_model(scaled_prices)

    # Equity tracking
    subaccount = await indexer_client.account.get_subaccount(address, 0)
    initial_balance = float(subaccount.quote_balance)
    equity_history = [(datetime.now(), initial_balance)]

    def plot_equity():
        times, equities = zip(*equity_history)
        plt.figure(figsize=(10, 5))
        plt.plot(times, equities, label="Equity")
        plt.title("Equity Curve")
        plt.xlabel("Time")
        plt.ylabel("USDC")
        plt.legend()
        plt.grid()
        plt.savefig("equity_curve.png")
        print("Equity curve saved to equity_curve.png")

    # Get clob_pair_id for MARKET
    markets = await indexer_client.markets.get_perpetual_markets()
    clob_pair_id = None
    for market in markets.markets.values():
        if market.ticker == MARKET:
            clob_pair_id = ClobPairId(int(market.clob_pair_id))
            break
    if not clob_pair_id:
        raise ValueError(f"Market {MARKET} not found.")

    # Trading loop
    while True:
        print("\n--- Trading Cycle ---")
        await check_and_faucet()

        # Fetch latest candle
        latest_df = await fetch_candles(limit=1)
        current_price = float(latest_df["close"].iloc[-1])
        print(f"Current price: {current_price}")

        # Update data
        prices = np.append(prices, [[current_price]], axis=0)[-HISTORY_LIMIT:]
        scaled_prices = scaler.transform(prices)

        # Retrain model periodically
        if len(equity_history) % 24 == 0:
            print("Retraining model...")
            model = train_model(scaled_prices)

        # Predict next price
        model.eval()
        with torch.no_grad():
            last_seq = torch.tensor(scaled_prices[-SEQUENCE_LENGTH:]).unsqueeze(0).unsqueeze(-1).float()
            predicted_scaled = model(last_seq)
            predicted = scaler.inverse_transform(predicted_scaled.numpy())[0][0]
        print(f"Predicted next price: {predicted}")

        # Decide signal
        signal = "BUY" if predicted > current_price else "SELL"

        # Get balance and positions
        subaccount = await indexer_client.account.get_subaccount(address, 0)
        balance = float(subaccount.quote_balance)
        positions = subaccount.open_positions.get(MARKET, {})
        current_position = float(positions.get("size", 0)) if positions else 0
        print(f"Balance: {balance}, Current position size: {current_position}")

        # Calculate position size for 1% risk
        risk_amount = balance * RISK_PER_TRADE
        stop_distance = current_price * STOP_LOSS_PCT
        position_value = risk_amount / STOP_LOSS_PCT
        size = position_value / current_price
        size_quantums = int(size * 1_000_000)  # Convert to quantums (adjust based on market specs)

        # Construct and place order
        order_side = OrderSide.BUY if signal == "BUY" else OrderSide.SELL
        if signal == "BUY":
            if current_position < 0:
                # Close short
                close_order = ShortTermOrder(
                    wallet=wallet,
                    clob_pair_id=clob_pair_id,
                    side=OrderSide.BUY.value,
                    quantums=abs(int(current_position * 1_000_000)),
                    subticks=0,  # Market order
                    time_in_force=TimeInForce.IOC.value,
                    good_til_block_time=0
                )
                await node_client.place_short_order_and_broadcast(wallet, close_order)
                print("Closed short position.")
            if current_position <= 0:
                # Open long
                new_order = ShortTermOrder(
                    wallet=wallet,
                    clob_pair_id=clob_pair_id,
                    side=OrderSide.BUY.value,
                    quantums=size_quantums,
                    subticks=0,
                    time_in_force=TimeInForce.IOC.value,
                    good_til_block_time=0
                )
                await node_client.place_short_order_and_broadcast(wallet, new_order)
                print(f"Opened long position of size {size}.")
        elif signal == "SELL":
            if current_position > 0:
                # Close long
                close_order = ShortTermOrder(
                    wallet=wallet,
                    clob_pair_id=clob_pair_id,
                    side=OrderSide.SELL.value,
                    quantums=abs(int(current_position * 1_000_000)),
                    subticks=0,
                    time_in_force=TimeInForce.IOC.value,
                    good_til_block_time=0
                )
                await node_client.place_short_order_and_broadcast(wallet, new_order)
                print("Closed long position.")
            if current_position >= 0:
                # Open short
                new_order = ShortTermOrder(
                    wallet=wallet,
                    clob_pair_id=clob_pair_id,
                    side=OrderSide.SELL.value,
                    quantums=size_quantums,
                    subticks=0,
                    time_in_force=TimeInForce.IOC.value,
                    good_til_block_time=0
                )
                await node_client.place_short_order_and_broadcast(wallet, new_order)
                print(f"Opened short position of size {size}.")

        # Update equity
        subaccount = await indexer_client.account.get_subaccount(address, 0)
        new_balance = float(subaccount.quote_balance)
        equity_history.append((datetime.now(), new_balance))
        print(f"Updated equity: {new_balance}")
        plot_equity()

        # Sleep
        print(f"Sleeping for {SLEEP_INTERVAL / 3600} hours...")
        await asyncio.sleep(SLEEP_INTERVAL)

if __name__ == "__main__":
    asyncio.run(main())
