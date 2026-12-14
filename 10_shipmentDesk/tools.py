DELAY_RATE = 0.10
DELAY_CAP = 100.0
DAMAGE_RATE = 0.50
LOST_RATE = 1.00


def calculate_delay_compensation(shipment_value: float) -> dict:
    if shipment_value < 0:
        raise ValueError("shipment_value cannot be negative")

    raw = shipment_value * DELAY_RATE
    compensation = round(min(raw, DELAY_CAP), 2)

    return {
        "category": "delayed",
        "shipment_value": shipment_value,
        "compensation": compensation,
        "capped": raw > DELAY_CAP,
        "rule": f"{int(DELAY_RATE * 100)}% of shipment value, max ${DELAY_CAP:.0f}",
    }


def calculate_damage_compensation(shipment_value : float) -> dict:
    if shipment_value < 0:
        raise ValueError("shipment_value cannot be negative")

    compensation = round(shipment_value * DAMAGE_RATE, 2)

    return {
        "category": "damaged",
        "shipment_value": shipment_value,
        "compensation" : compensation,
        "capped": False,
        "rule" : f"{int(DAMAGE_RATE * 100)}% of shipment value"
    }

def calculate_lost_compensation(shipment_value : float) -> dict:
    if shipment_value < 0:
        raise ValueError("shipement_value cannot be negative")

    compensation = round(shipment_value * LOST_RATE, 2)

    return {
        "category": "lost",
        "shipment_value": shipment_value,
        "compensation": compensation,
        "capped": False,
        "rule" : f"{int(LOST_RATE * 100)}% of shipment value (full refund)"
    }


if __name__ == "__main__":
    # for value in [0, 250, 1000, 5000]:
    #     print(calculate_delay_compensation(value))
    # try:
    #     calculate_delay_compensation(-10)
    # except ValueError as e:
    #     print("Rejected:", e)

    # print("\n--- damage ---")
    # for value in [0, 120, 300, 2000]:
    #     print(calculate_damage_compensation(value))

    print("\n--- lost ---")
    for value in [0, 150, 450, 3000]:
        print(calculate_lost_compensation(value))
