def build_chart(symbol, df, direction, signal_time, trend_points):
    chart_path = CHART_DIR / f"{symbol}_{direction}.png"

    data = df.tail(120).copy()

    fig, ax = plt.subplots(figsize=(16, 9))
    fig.patch.set_facecolor("#101820")
    ax.set_facecolor("#101820")

    x_values = mdates.date2num(data.index.to_pydatetime())

    candle_width = (
        np.median(np.diff(x_values)) * 0.65
        if len(x_values) > 1 else 0.001
    )

    # ---------------- CANDLESTICKS ----------------
    for x, (_, row) in zip(x_values, data.iterrows()):
        o = float(row["Open"])
        h = float(row["High"])
        l = float(row["Low"])
        c = float(row["Close"])

        color = "#00c087" if c >= o else "#f6465d"

        ax.plot([x, x], [l, h], color=color, linewidth=1)

        body = Rectangle(
            (x - candle_width / 2, min(o, c)),
            candle_width,
            max(abs(c - o), 0.00001),
            facecolor=color,
            edgecolor=color
        )
        ax.add_patch(body)

    # ---------------- MARKET STRUCTURE ----------------
    highs, lows = confirmed_pivots(data)

    previous_high = None
    previous_low = None

    for p in highs:
        if previous_high is None:
            label = "H"
        elif p["price"] > previous_high:
            label = "HH"
        else:
            label = "LH"

        previous_high = p["price"]

        ax.scatter(
            [mdates.date2num(parse_time(p["time"]).to_pydatetime())],
            [p["price"]],
            color="#f6465d",
            s=28,
            zorder=5
        )

        ax.annotate(
            label,
            (
                mdates.date2num(parse_time(p["time"]).to_pydatetime()),
                p["price"]
            ),
            xytext=(0, 9),
            textcoords="offset points",
            color="#ff8c9b",
            fontsize=9,
            ha="center"
        )

    for p in lows:
        if previous_low is None:
            label = "L"
        elif p["price"] > previous_low:
            label = "HL"
        else:
            label = "LL"

        previous_low = p["price"]

        ax.scatter(
            [mdates.date2num(parse_time(p["time"]).to_pydatetime())],
            [p["price"]],
            color="#00c087",
            s=28,
            zorder=5
        )

        ax.annotate(
            label,
            (
                mdates.date2num(parse_time(p["time"]).to_pydatetime()),
                p["price"]
            ),
            xytext=(0, -15),
            textcoords="offset points",
            color="#00d9a0",
            fontsize=9,
            ha="center"
        )

    # ---------------- DYNAMIC TRENDLINE ----------------
    points = list(trend_points or [])

    if len(points) < 2:
        candidates = lows if direction in ("LONG", "BUY") else highs
        points = candidates[-2:]

    break_detected = False

    if len(points) >= 2:
        p1, p2 = points[-2], points[-1]

        t1 = parse_time(p1["time"])
        t2 = parse_time(p2["time"])

        if t1 is not None and t2 is not None and t2 > t1:
            x1 = mdates.date2num(t1.to_pydatetime())
            x2 = mdates.date2num(t2.to_pydatetime())

            y1 = float(p1["price"])
            y2 = float(p2["price"])

            slope = (y2 - y1) / (x2 - x1)

            line_end = x_values[-1] + (
                x_values[-1] - x_values[-2]
                if len(x_values) > 1 else 0.001
            ) * 5

            line_x = np.array([x1, line_end])
            line_y = y1 + slope * (line_x - x1)

            ax.plot(
                line_x,
                line_y,
                color="#f0b90b",
                linewidth=2,
                linestyle="--",
                label="Dynamic Trendline"
            )

            # ---------------- CLOSED CANDLE BREAK ----------------
            if len(data) >= 2:
                previous_x = x_values[-2]
                current_x = x_values[-1]

                previous_line = y1 + slope * (previous_x - x1)
                current_line = y1 + slope * (current_x - x1)

                previous_close = float(data["Close"].iloc[-2])
                current_close = float(data["Close"].iloc[-1])

                if direction in ("LONG", "BUY"):
                    break_detected = (
                        previous_close >= previous_line
                        and current_close < current_line
                    )
                else:
                    break_detected = (
                        previous_close <= previous_line
                        and current_close > current_line
                    )

                if break_detected:
                    ax.scatter(
                        [x_values[-1]],
                        [current_close],
                        marker="X",
                        color="#ff3030",
                        s=150,
                        zorder=10
                    )

                    ax.annotate(
                        "TRENDLINE BREAK",
                        (x_values[-1], current_close),
                        xytext=(8, 12),
                        textcoords="offset points",
                        color="#ff5555",
                        fontsize=9,
                        fontweight="bold"
                    )

    # ---------------- SIGNAL MARKER ----------------
    signal_dt = parse_time(signal_time)

    if signal_dt is not None:
        matches = data[data.index == signal_dt]

        if not matches.empty:
            signal_row = matches.iloc[0]

            marker_price = (
                float(signal_row["Low"])
                if direction in ("LONG", "BUY")
                else float(signal_row["High"])
            )

            ax.scatter(
                [mdates.date2num(signal_dt.to_pydatetime())],
                [marker_price],
                color="#00e676" if direction in ("LONG", "BUY") else "#ff3030",
                marker="^" if direction in ("LONG", "BUY") else "v",
                s=160,
                zorder=12
            )

    # ---------------- CHART STYLE ----------------
    ax.set_title(
        f"SMART RADAR | {symbol} | {direction}",
        color="white",
        fontsize=17
    )

    ax.xaxis_date()
    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%m-%d %H:%M")
    )

    ax.tick_params(colors="white")
    ax.grid(True, color="#34404a", alpha=0.35)

    for spine in ax.spines.values():
        spine.set_color("#34404a")

    ax.legend(
        facecolor="#101820",
        labelcolor="white",
        loc="upper left"
    )

    fig.autofmt_xdate()
    fig.tight_layout()

    fig.savefig(
        chart_path,
        dpi=160,
        facecolor=fig.get_facecolor()
    )

    plt.close(fig)

    return chart_path