use brain_db_sdk::wire::cbor::to_cbor_bytes;

use super::*;

#[derive(serde::Serialize)]
struct TransactionIdOnly {
    #[serde(with = "brain_db_sdk::wire::cbor::byte_array16")]
    txn_id: [u8; 16],
}

#[test]
fn transaction_commit_serializes_only_the_supplied_id() {
    for txn_id in [[0x35; 16], [0x91; 16]] {
        let payload = to_cbor_bytes(&terminal_commit_request(txn_id));
        assert_eq!(payload, to_cbor_bytes(&TransactionIdOnly { txn_id }));
    }
}
