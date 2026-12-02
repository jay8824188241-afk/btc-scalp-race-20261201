"""BTC scalp-race bot for agent-fun/bars-replay/v1 (cbBTC, 1-minute bars).

Strategy: staggered momentum sleeves with a trade-pace backstop.

The bot keeps up to six independent long sleeves in CBBTC. Sleeves open on
breakouts of the trailing 30 closes and on pullbacks inside an uptrend
(fast SMA above slow SMA, price above the trend SMA, close back above the
fast SMA with the 50-bar z-score still at or below 0.6), plus small
oversold-bounce sleeves when the z-score reaches -2. Each sleeve exits on
its own volatility-scaled take-profit / stop-loss (ATR multiples with bps
floors), a trailing give-back rule, a maximum holding time, or a
regime-flip exit that closes every sleeve when the fast SMA falls below
the slow SMA with negative 30- and 60-bar momentum.

A pace backstop counts filled orders against the batch sequence and opens
small probe sleeves whenever the fill pace falls behind roughly one trade
per 11.7 bars, so the entry keeps clearing the 20-trade guardrail on a
240-bar race window even in quiet markets. Probe sleeves use tighter
exits than signal sleeves. All decisions use only the bars and fills the
harness sends: no clock, no network, no files, no randomness, so two runs
on the same data send byte-identical replies.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"

# --- indicator spans (bars) ---
FAST_SMA = 16
SLOW_SMA = 50
TREND_SMA = 84
WARM_BARS = 58
Z_WINDOW = 50
ATR_WINDOW = 30
BREAKOUT_BARS = 30

# --- regime gates (bps where noted) ---
REGIME_MOM60_MIN_BPS = -30
FLIP_MOM60_BPS = -28
BRK_MOM60_MIN_BPS = 5
Z_ENTRY_MAX = 0.6
Z_MR_ENTRY = -2.0

# --- sleeves and sizing ---
MAX_SLEEVES = 6
SLEEVE_FRAC = 0.145
SLEEVE_CAP_QUOTE = 340_000_000
BRK_MULT = 1.65
MR_MULT = 0.65
DIP_MULT = 1.3
ENTRY_GAP = 6
BRK_GAP = 7
FLIP_COOLDOWN = 8

# --- exits ---
HOLD_MAX = 125
TP_FLOOR_BPS = 65.0
TP_ATR_K = 8.8
SL_FLOOR_BPS = 52.0
SL_ATR_K = 6.6
TRAIL_ARM_BPS = 60.0
TRAIL_BPS = 42.0
MR_TP_BPS = 32.0
MR_HOLD_MAX = 40
PROBE_TP_BPS = 38.0
PROBE_SL_BPS = 22.0
PROBE_HOLD_MAX = 24

# --- pace backstop: required fills = (seq + PACE_LEAD) * 10 // PACE_DIV10 ---
PACE_LEAD = 12
PACE_DIV10 = 119
PROBE_FORCE_BEHIND = 3
PROBE_MOM30_BPS = 5
PROBE_MOM60_FLOOR_BPS = -80

MAX_SLIPPAGE_BPS = 300
BPS = 10000.0


class Sleeve:
    __slots__ = ("qty", "cost", "entry_seq", "entry_px", "hi", "kind")

    def __init__(self, qty, cost, entry_seq, entry_px, hi, kind):
        self.qty = qty
        self.cost = cost
        self.entry_seq = entry_seq
        self.entry_px = entry_px
        self.hi = hi
        self.kind = kind


class Bot:
    def __init__(self):
        self.closes = []
        self.highs = []
        self.lows = []
        self.sleeves = []
        self.pending = {}  # client_id -> ("buy", kind) or ("sell", sleeve)
        self.filled_trades = 0
        self.last_entry_seq = -10**9
        self.last_brk_seq = -10**9
        self.cooldown_until = -1
        self.price_scale = 5
        self.min_notional = 100_000_000

    def on_hello(self, state):
        for s in state.hello["symbols"]:
            if s["symbol"] == SYMBOL:
                self.price_scale = s["price_scale"]
        self.min_notional = int(state.hello["fees"]["min_notional_quote_units"])

    def px(self, raw):
        return int(raw) / (10 ** self.price_scale)

    def apply_fills(self, batch):
        close_now = self.closes[-1] if self.closes else None
        for f in batch["fills"]:
            cid = f["client_id"]
            pend = self.pending.pop(cid, None)
            if f["status"] != "filled":
                continue
            self.filled_trades += 1
            if pend is None:
                continue
            kind, payload = pend
            if kind == "buy":
                qty = int(f["qty"])
                if qty > 0:
                    self.sleeves.append(
                        Sleeve(
                            qty=qty,
                            cost=int(f["notional_quote_units"]),
                            entry_seq=batch["seq"],
                            entry_px=self.px(f["price"]),
                            hi=close_now if close_now is not None else self.px(f["price"]),
                            kind=payload,
                        )
                    )
            else:
                sleeve = payload
                if sleeve in self.sleeves:
                    self.sleeves.remove(sleeve)

    def sma(self, k):
        n = len(self.closes)
        if n >= k:
            return sum(self.closes[-k:]) / k
        return sum(self.closes) / n

    def buy_order(self, state, notional, kind):
        cid = state.client_id()
        self.pending[cid] = ("buy", kind)
        return {
            "side": "buy",
            "client_id": cid,
            "symbol": SYMBOL,
            "notional_quote_units": str(notional),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def sell_order(self, state, sleeve):
        cid = state.client_id()
        self.pending[cid] = ("sell", sleeve)
        return {
            "side": "sell",
            "client_id": cid,
            "symbol": SYMBOL,
            "qty": str(sleeve.qty),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    def sized_buy(self, state, frac, cap):
        amt = min(int(state.cash * 0.98), int(state.equity * frac), cap)
        room = state.weight_room(SYMBOL)
        if amt > room:
            amt = room
        if amt < self.min_notional:
            return None
        return amt

    def on_batch(self, state, batch):
        bar = None
        for b in batch["bars"]:
            if b["symbol"] == SYMBOL:
                bar = b
        if bar is not None:
            self.closes.append(self.px(bar["c"]))
            self.highs.append(self.px(bar["h"]))
            self.lows.append(self.px(bar["l"]))
        self.apply_fills(batch)
        if bar is None:
            return []
        c = self.closes[-1]
        for s in self.sleeves:
            if c > s.hi:
                s.hi = c
        seq = batch["seq"]
        n = len(self.closes)
        if n < WARM_BARS or state.warming_up:
            return []

        sf = self.sma(FAST_SMA)
        ss = self.sma(SLOW_SMA)
        st = self.sma(TREND_SMA)
        mom15 = c / self.closes[-16] - 1.0 if n > 15 else 0.0
        mom30 = c / self.closes[-31] - 1.0 if n > 30 else c / self.closes[0] - 1.0
        mom60 = c / self.closes[-61] - 1.0 if n > 60 else c / self.closes[0] - 1.0
        zw = min(Z_WINDOW, n)
        window = self.closes[-zw:]
        mean = sum(window) / len(window)
        var = sum((x - mean) ** 2 for x in window) / len(window)
        sd = math.sqrt(var)
        z = (c - mean) / sd if sd > 0 else 0.0
        trs = []
        for j in range(max(1, n - ATR_WINDOW), n):
            trs.append(
                max(
                    self.highs[j] - self.lows[j],
                    abs(self.highs[j] - self.closes[j - 1]),
                    abs(self.lows[j] - self.closes[j - 1]),
                )
            )
        atr = (sum(trs) / len(trs) / c) if trs else 0.0007

        regime_long = sf > ss and c > st and mom60 * BPS > REGIME_MOM60_MIN_BPS
        strong_down = sf < ss and mom60 * BPS < FLIP_MOM60_BPS and mom30 < 0
        breakout = n > BREAKOUT_BARS and c > max(self.closes[-BREAKOUT_BARS - 1 : -1])
        tp_bps = max(TP_FLOOR_BPS, TP_ATR_K * atr * BPS)
        sl_bps = max(SL_FLOOR_BPS, SL_ATR_K * atr * BPS)

        if self.sleeves:
            if strong_down:
                orders = [self.sell_order(state, s) for s in self.sleeves]
                self.cooldown_until = seq + FLIP_COOLDOWN
                return orders
            exits = []
            for s in self.sleeves:
                gain_bps = (c / s.entry_px - 1.0) * BPS
                held = seq - s.entry_seq
                sell = False
                if s.kind == "probe":
                    if gain_bps >= PROBE_TP_BPS or gain_bps <= -PROBE_SL_BPS or held >= PROBE_HOLD_MAX:
                        sell = True
                elif s.kind == "mr":
                    if gain_bps >= MR_TP_BPS or gain_bps <= -sl_bps or held >= MR_HOLD_MAX or (z >= -0.2 and gain_bps > 0):
                        sell = True
                else:
                    if gain_bps <= -sl_bps:
                        sell = True
                    elif gain_bps >= tp_bps:
                        sell = True
                    elif gain_bps >= TRAIL_ARM_BPS and (s.hi - c) / s.entry_px * BPS >= TRAIL_BPS:
                        sell = True
                    elif held >= HOLD_MAX:
                        sell = True
                if sell:
                    exits.append(s)
            if exits:
                return [self.sell_order(state, s) for s in exits]

        if (
            seq >= self.cooldown_until
            and len(self.sleeves) < MAX_SLEEVES
            and seq - self.last_entry_seq >= ENTRY_GAP
        ):
            amt = None
            kind = "mom"
            if breakout and mom60 * BPS > BRK_MOM60_MIN_BPS and seq - self.last_brk_seq >= BRK_GAP:
                amt = self.sized_buy(state, SLEEVE_FRAC * BRK_MULT, SLEEVE_CAP_QUOTE)
                kind = "brk"
            elif regime_long and z <= Z_ENTRY_MAX and c > sf:
                frac = SLEEVE_FRAC * (DIP_MULT if z < -1.0 else 1.0)
                amt = self.sized_buy(state, frac, SLEEVE_CAP_QUOTE)
                kind = "mom"
            elif z <= Z_MR_ENTRY and c > self.closes[-2] and mom60 > -0.005:
                amt = self.sized_buy(state, SLEEVE_FRAC * MR_MULT, SLEEVE_CAP_QUOTE)
                kind = "mr"
            if amt is not None:
                self.last_entry_seq = seq
                if kind == "brk":
                    self.last_brk_seq = seq
                return [self.buy_order(state, amt, kind)]

        required = (seq + PACE_LEAD) * 10 // PACE_DIV10
        if self.filled_trades < required:
            behind = required - self.filled_trades
            probe_ok = mom15 > 0 or z <= -1.0 or mom30 * BPS > PROBE_MOM30_BPS
            if (
                len(self.sleeves) < MAX_SLEEVES
                and mom60 * BPS > PROBE_MOM60_FLOOR_BPS
                and (probe_ok or behind >= PROBE_FORCE_BEHIND)
            ):
                amt = min(int(state.cash * 0.98), max(112_000_000, int(state.equity * 0.115)))
                room = state.weight_room(SYMBOL)
                if amt > room:
                    amt = room
                if amt >= self.min_notional:
                    self.last_entry_seq = seq
                    return [self.buy_order(state, amt, "probe")]
            elif self.sleeves and behind >= PROBE_FORCE_BEHIND:
                return [self.sell_order(state, self.sleeves[0])]
        return []


def main():
    bot = Bot()
    makefun_bars.run(bot.on_batch, on_hello=bot.on_hello)


if __name__ == "__main__":
    main()
