package eu.kanade.tachiyomi.di

import androidx.sqlite.db.SupportSQLiteDatabase
import app.cash.sqldelight.db.QueryResult
import app.cash.sqldelight.db.SqlSchema
import app.cash.sqldelight.driver.android.AndroidSqliteDriver
import logcat.LogPriority
import tachiyomi.core.common.util.system.logcat

/**
 * SQLite driver callback that preserves tables/rows across schema downgrades
 * so switching between builds never crashes or wipes user database state.
 */
internal class NonDestructiveDatabaseCallback(
    schema: SqlSchema<QueryResult.Value<Unit>>,
    private val onWarn: (String) -> Unit = { message -> logcat(LogPriority.WARN) { message } },
) : AndroidSqliteDriver.Callback(schema) {

    override fun onOpen(db: SupportSQLiteDatabase) {
        super.onOpen(db)
        setPragma(db, "foreign_keys = ON")
        setPragma(db, "journal_mode = WAL")
        setPragma(db, "synchronous = NORMAL")
    }

    override fun onDowngrade(db: SupportSQLiteDatabase, oldVersion: Int, newVersion: Int) {
        // Skip super.onDowngrade (throws SQLiteException) and keep all tables/rows intact.
        onWarn("Allowing non-destructive database downgrade from version $oldVersion to $newVersion")
    }

    private fun setPragma(db: SupportSQLiteDatabase, pragma: String) {
        db.query("PRAGMA $pragma").use { cursor ->
            cursor.moveToFirst()
        }
    }
}
