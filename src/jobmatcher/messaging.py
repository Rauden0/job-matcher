import zlib

import aio_pika
from aio_pika.abc import AbstractChannel, AbstractExchange

EXCHANGE = "jobs"
MAX_DECODED_BYTES = 5 * 1024 * 1024


async def declare_topology(channel: AbstractChannel) -> AbstractExchange:
    return await channel.declare_exchange(EXCHANGE, aio_pika.ExchangeType.TOPIC, durable=True)


def message(body: bytes, *, message_id: str, type: str) -> aio_pika.Message:
    return aio_pika.Message(
        body,
        content_type="application/json",
        message_id=message_id,
        type=type,
        delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
    )


class UndecodableBody(ValueError):
    pass


def decode_body(body: bytes, encoding: str | None) -> bytes:
    if encoding in (None, "", "identity"):
        return body
    if encoding != "gzip":
        raise UndecodableBody(f"unsupported content encoding {encoding}")
    decompressor = zlib.decompressobj(wbits=31)
    try:
        decoded = decompressor.decompress(body, MAX_DECODED_BYTES)
    except zlib.error as exc:
        raise UndecodableBody(str(exc)) from exc
    if decompressor.unconsumed_tail:
        raise UndecodableBody(f"decoded body exceeds {MAX_DECODED_BYTES} bytes")
    if not decompressor.eof:
        raise UndecodableBody("truncated gzip body")
    if decompressor.unused_data:
        raise UndecodableBody("data after the gzip body (a second gzip member?)")
    return decoded
