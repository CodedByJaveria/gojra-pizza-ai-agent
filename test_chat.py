import unittest

from fastapi.testclient import TestClient

from main import app
from order_flow import CONFIRMED_PROTOTYPE_ORDERS, SESSIONS


class ChatOrderFlowTests(unittest.TestCase):
    def setUp(self):
        SESSIONS.clear()
        CONFIRMED_PROTOTYPE_ORDERS.clear()
        self.client = TestClient(app)

    def test_existing_qa_and_guardrails(self):
        r1 = self.client.post("/chat", json={"message": "Shop ka address kya hai?"})
        self.assertEqual(r1.status_code, 200)
        self.assertIn("123 Main Street", r1.json()["reply"])
        self.assertTrue(r1.json()["session_id"])

        r2 = self.client.post("/chat", json={"message": "Delivery charges kitne hain?"})
        self.assertEqual(r2.status_code, 200)
        self.assertIn("Free delivery on orders over $25", r2.json()["reply"])

        r3 = self.client.post("/chat", json={"message": "Kya aap cash on delivery accept karte hain?"})
        self.assertEqual(r3.status_code, 200)
        self.assertIn("not available yet", r3.json()["reply"])
        self.assertEqual(r3.json()["sources"], [])

        r4 = self.client.post("/chat", json={"message": "What is the weather on Mars?"})
        self.assertEqual(r4.status_code, 200)
        self.assertEqual(r4.json()["sources"], [])

        r5 = self.client.post("/chat", json={"message": "   "})
        self.assertEqual(r5.status_code, 400)

    def test_step_by_step_pickup_order_and_cancel(self):
        sid = "pickup-user"

        r1 = self.client.post("/chat", json={"session_id": sid, "message": "I want to order a pizza"})
        self.assertEqual(r1.status_code, 200)
        self.assertIn("flavor", r1.json()["reply"].lower())
        self.assertIn("no order will be placed", r1.json()["reply"].lower())

        r2 = self.client.post("/chat", json={"session_id": sid, "message": "BBQ Chicken"})
        self.assertIn("size", r2.json()["reply"].lower())

        r3 = self.client.post("/chat", json={"session_id": sid, "message": "Medium"})
        self.assertIn("how many", r3.json()["reply"].lower())

        r4 = self.client.post("/chat", json={"session_id": sid, "message": "2"})
        self.assertIn("delivery or pickup", r4.json()["reply"].lower())

        r5 = self.client.post("/chat", json={"session_id": sid, "message": "pickup"})
        reply5 = r5.json()["reply"]
        self.assertIn("2x Medium 12-inch BBQ Chicken Pizza", reply5)
        self.assertIn("$36 total", reply5)
        self.assertIn("not confirmed or placed yet", reply5)

        r6 = self.client.post("/chat", json={"session_id": sid, "message": "no"})
        self.assertIn("cancelled", r6.json()["reply"].lower())
        self.assertEqual(CONFIRMED_PROTOTYPE_ORDERS.get(sid, []), [])

    def test_delivery_order_with_prefilled_details_and_confirmation(self):
        sid = "delivery-user"

        r1 = self.client.post(
            "/chat",
            json={"session_id": sid, "message": "Mujhe 2 large pepperoni pizzas order karni hain."},
        )
        self.assertIn("delivery or pickup", r1.json()["reply"].lower())

        r2 = self.client.post("/chat", json={"session_id": sid, "message": "delivery"})
        self.assertIn("address", r2.json()["reply"].lower())

        r3 = self.client.post("/chat", json={"session_id": sid, "message": "House 14, Street 5, Block B"})
        self.assertIn("phone number", r3.json()["reply"].lower())

        r4 = self.client.post("/chat", json={"session_id": sid, "message": "03001234567"})
        reply4 = r4.json()["reply"]
        self.assertIn("2x Large 16-inch Pepperoni Feast Pizza", reply4)
        self.assertIn("$40 total", reply4)
        self.assertIn("House 14, Street 5, Block B", reply4)
        self.assertIn("03001234567", reply4)
        self.assertIn("not confirmed or placed yet", reply4)

        r5 = self.client.post("/chat", json={"session_id": sid, "message": "yes"})
        reply5 = r5.json()["reply"]
        self.assertIn("local prototype only", reply5.lower())
        self.assertIn("no real order has been placed", reply5.lower())
        self.assertEqual(len(CONFIRMED_PROTOTYPE_ORDERS[sid]), 1)

    def test_sessions_do_not_mix_and_mid_order_questions_work(self):
        self.client.post("/chat", json={"session_id": "alice", "message": "Order pepperoni pizza"})
        self.client.post("/chat", json={"session_id": "bob", "message": "Order veggie pizza"})

        # Alice asks a side question mid-order
        r_mid = self.client.post(
            "/chat",
            json={"session_id": "alice", "message": "Delivery charges kitne hain?"},
        )
        self.assertIn("Free delivery on orders over $25", r_mid.json()["reply"])
        self.assertIn("Which size", r_mid.json()["reply"])

        # Alice answers size, Bob answers size independently
        r_alice = self.client.post("/chat", json={"session_id": "alice", "message": "large"})
        r_bob = self.client.post("/chat", json={"session_id": "bob", "message": "small"})
        self.assertIn("how many", r_alice.json()["reply"].lower())
        self.assertIn("how many", r_bob.json()["reply"].lower())
        self.assertEqual(SESSIONS["alice"]["order"]["flavor"], "pepperoni")
        self.assertEqual(SESSIONS["bob"]["order"]["flavor"], "veggie")


if __name__ == "__main__":
    unittest.main()
