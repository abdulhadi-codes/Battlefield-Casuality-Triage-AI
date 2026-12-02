class CasualtyStore:
    def __init__(self):
        self.casualties = {}
        self.counter = 1

    def next_id(self):
        casualty_id = f"C{self.counter:04d}"
        self.counter += 1
        return casualty_id

    def add(self, casualty_id, record):
        self.casualties[casualty_id] = record

    def get(self, casualty_id):
        return self.casualties.get(casualty_id)

    def list_all(self):
        return list(self.casualties.values())

    def update_vitals(self, casualty_id, vitals, assessment):
        self.casualties[casualty_id]["latest_vitals"] = vitals
        self.casualties[casualty_id]["assessment"] = assessment


store = CasualtyStore()